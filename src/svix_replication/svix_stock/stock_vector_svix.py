import pandas as pd
import numpy as np
from typing import List, Dict, Any
import gc
from numba import jit

from ..config import ReplicationConfig
from ..utils import CalculationNotPossible


# Numba-compiled function for delta strike calculation
@jit(nopython=True)
def calculate_deltas_numba(strikes):
    """Fast numba-compiled delta calculation."""
    n = len(strikes)
    deltas = np.zeros(n)

    if n <= 1:
        return deltas

    deltas[0] = strikes[1] - strikes[0]
    deltas[-1] = strikes[-1] - strikes[-2]

    if n > 2:
        for i in range(1, n - 1):
            deltas[i] = (strikes[i + 1] - strikes[i - 1]) / 2

    return deltas


class VectorizedStockSVIX:
    def __init__(self, merged_data, config: ReplicationConfig):
        self.data = merged_data
        self.config = config

        # Pre-compute commonly used data
        self._preprocess_data()

    def _preprocess_data(self):
        """Pre-process data for faster access during calculations."""
        print("Stock SVIX Preprocessing", end=" → ")

        # Ensure data types are optimal
        self.data = self.data.copy()

        # Convert to categorical for groupby operations (much faster)
        self.data["date"] = pd.to_datetime(self.data["date"])
        self.data["secid"] = self.data["secid"].astype("int32")
        self.data["term"] = self.data["term"].astype("int16")

        # Pre-sort data for faster groupby operations
        self.data = self.data.sort_values(["date", "term", "secid", "impl_strike"])

        # Create boolean masks for option types (faster than string comparison)
        self.data["is_put"] = (self.data["option_type"] == "P").astype(bool)
        self.data["is_call"] = (self.data["option_type"] == "C").astype(bool)

        print("Completed")

    def calculate_all_svix_chunked(
        self, chunk_size=500
    ):  # Increased default chunk size
        """Optimized chunked SVIX calculation."""
        unique_combinations = (
            self.data[["date", "term"]].drop_duplicates().sort_values(["date", "term"])
        )

        total_chunks = len(unique_combinations) // chunk_size + (
            1 if len(unique_combinations) % chunk_size > 0 else 0
        )
        print(
            f"Date-term combinations: {len(unique_combinations):,}, Chunks: {total_chunks}, Size:{chunk_size}:"
        )

        results = []

        for i in range(0, len(unique_combinations), chunk_size):
            chunk_combinations = unique_combinations.iloc[i : i + chunk_size]

            # Filter data for these date-term combinations
            chunk_data = self.data.merge(
                chunk_combinations, on=["date", "term"], how="inner"
            )

            print(
                f"Chunk: {i//chunk_size + 1}/{total_chunks}, Combinations: {len(chunk_combinations)}, Records: {len(chunk_data):,}"
            )

            # Process this chunk
            chunk_results = self._process_chunk_svix_optimized(chunk_data)
            results.extend(chunk_results)

            # Clean up memory
            del chunk_data, chunk_results
            gc.collect()

        return pd.DataFrame(results)

    def _process_chunk_svix_optimized(self, chunk_data):
        """Optimized chunk processing with vectorized operations."""
        results = []

        # Group by date and days first (fewer groups)
        for (date, term), date_term_group in chunk_data.groupby(
            ["date", "term"], sort=False
        ):
            # Pre-compute reference data for this date-term combination
            ref_data = date_term_group.groupby("secid").first()

            # Process all securities for this date-term at once
            for secid in date_term_group["secid"].unique():
                try:
                    stock_data = date_term_group[date_term_group["secid"] == secid]
                    ref_row = ref_data.loc[secid]

                    # Fast option selection and SVIX calculation
                    svix_result = self._calculate_svix_vectorized(
                        stock_data, ref_row, date, term, secid
                    )

                    if svix_result is not None:
                        results.append(svix_result)

                except Exception as e:
                    # Skip failed calculations silently for performance
                    continue

        return results

    def _calculate_svix_vectorized(self, stock_data, ref_row, date, term, secid):
        """Fully vectorized SVIX calculation for a single stock."""
        zero_strike = ref_row["zero_strike"]

        # Vectorized option selection using boolean indexing
        strikes = stock_data["impl_strike"].values
        premiums = stock_data["impl_premium"].values
        is_put = stock_data["is_put"].values
        is_call = stock_data["is_call"].values

        # Create masks
        at_zero_mask = strikes == zero_strike
        below_zero_mask = strikes < zero_strike
        above_zero_mask = strikes > zero_strike

        # Select OTM options
        otm_put_mask = is_put & below_zero_mask
        otm_call_mask = is_call & above_zero_mask
        selected_mask = otm_put_mask | otm_call_mask

        # Handle ATM options
        atm_put_mask = is_put & at_zero_mask
        atm_call_mask = is_call & at_zero_mask

        atm_puts = premiums[atm_put_mask]
        atm_calls = premiums[atm_call_mask]

        # Create final arrays
        final_strikes = strikes[selected_mask]
        final_premiums = premiums[selected_mask]

        # Add ATM option if both exist (averaged)
        if len(atm_puts) > 0 and len(atm_calls) > 0:
            avg_premium = (atm_puts[0] + atm_calls[0]) / 2
            final_strikes = np.append(final_strikes, zero_strike)
            final_premiums = np.append(final_premiums, avg_premium)
        elif len(atm_puts) > 0:
            final_strikes = np.append(final_strikes, zero_strike)
            final_premiums = np.append(final_premiums, atm_puts[0])
        elif len(atm_calls) > 0:
            final_strikes = np.append(final_strikes, zero_strike)
            final_premiums = np.append(final_premiums, atm_calls[0])

        if len(final_strikes) < 2:
            return None

        # Sort by strike
        sort_idx = np.argsort(final_strikes)
        final_strikes = final_strikes[sort_idx]
        final_premiums = final_premiums[sort_idx]

        # Fast delta calculation using numba
        deltas = calculate_deltas_numba(final_strikes)

        # Calculate delta statistics
        delta_stats = {
            "delta_mean": np.mean(deltas),
            "delta_std": np.std(deltas),
            "delta_min": np.min(deltas),
            "delta_max": np.max(deltas),
            "zero_strike_delta": (
                deltas[final_strikes == zero_strike][0]
                if np.any(final_strikes == zero_strike)
                else None
            ),
        }

        # SVIX calculation
        strike_contrib = np.sum(deltas * final_premiums)

        time_to_maturity = ref_row["time_to_maturity_years"]
        forward_price = ref_row["forward_price"]
        risk_free_rate = ref_row["risk_free_rate"]

        # Use CRSP price as primary, fall back to Compustat if needed
        if "price_close_crsp" in ref_row and pd.notna(ref_row["price_close_crsp"]):
            underlying_price = ref_row["price_close_crsp"]
        elif "price_close_compustat" in ref_row and pd.notna(
            ref_row["price_close_compustat"]
        ):
            underlying_price = ref_row["price_close_compustat"]
        else:
            return None  # No valid price data

        adjustment_term = (1 / time_to_maturity) * (
            (forward_price / zero_strike) - 1
        ) ** 2
        norm_factor = 2 / (
            time_to_maturity
            * underlying_price**2
            * np.exp(risk_free_rate * time_to_maturity)
        )
        svix = norm_factor * strike_contrib - adjustment_term

        return {
            "date": date,
            "secid": secid,
            "term": term,
            "svix": svix,
            "price_close_crsp": ref_row["price_close_crsp"],
            "price_close_compustat": ref_row.get("price_close_compustat"),
            "price_close_compustat_monthly": ref_row.get(
                "price_close_compustat_monthly"
            ),
            "forward_price": ref_row["forward_price"],
            "zero_strike": ref_row["zero_strike"],
            "risk_free_rate": ref_row["risk_free_rate"],
            "time_to_maturity_years": ref_row["time_to_maturity_years"],
            "market_cap_crsp": ref_row.get("market_cap_crsp"),
            "market_cap_compustat": ref_row.get("market_cap_compustat"),
            "market_cap_compustat_monthly": ref_row.get("market_cap_compustat_monthly"),
            "shares_outstanding_compustat": ref_row.get("shares_outstanding_compustat"),
            "shares_outstanding_crsp": ref_row.get("shares_outstanding_crsp"),
            "shares_outstanding_compustat_monthly": ref_row.get(
                "shares_outstanding_compustat_monthly"
            ),
            "return_daily_crsp": ref_row.get("return_daily_crsp"),
            "return_monthly_compustat": ref_row.get("return_monthly_compustat"),
            "option_count": len(final_strikes),
            **delta_stats,
            "adjustment_term": adjustment_term,
            "normalisation_factor": norm_factor,
            "strike_contribution": strike_contrib,
        }

    # Keep the old methods as fallback, but they won't be used in the optimized path
    def _process_chunk_svix(self, chunk_data):
        """Fallback method - use optimized version instead."""
        return self._process_chunk_svix_optimized(chunk_data)

    def _calculate_svix_for_date_term(self, group_data, date, term):
        """Legacy method - kept for compatibility."""
        results = []
        for secid, stock_data in group_data.groupby("secid"):
            ref_row = stock_data.iloc[0]
            result = self._calculate_svix_vectorized(
                stock_data, ref_row, date, term, secid
            )
            if result is not None:
                results.append(result)
        return results

    def _select_and_prepare_options(self, stock_data, zero_strike):
        """Legacy method - replaced by vectorized version."""
        # This method is kept for backward compatibility but not used in optimized path
        pass

    def _calculate_svix_direct(self, options_df, ref_row):
        """Legacy method - replaced by vectorized version."""
        pass

    def _calculate_delta_strikes_fast(self, df):
        """Legacy method - replaced by numba version."""
        pass

    def _descriptive_delta_stats(self, df: pd.DataFrame) -> dict:
        """Legacy method - integrated into vectorized calculation."""
        pass
