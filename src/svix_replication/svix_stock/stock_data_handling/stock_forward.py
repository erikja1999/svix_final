"""This function can't be used due to extremely high data set.
Full calculation would take around 1 minute per chunk times 600 chunks per year,
times 27 years"""

import pandas as pd
import numpy as np
import gc
from typing import Optional


class ForwardPriceCalculator:
    """
    Separate class for handling forward price calculations using put-call parity
    with strike matching methodology.
    """

    def __init__(self, strike_tolerance: float = 0.025):
        """
        Initialize the forward price calculator.

        Args:
            strike_tolerance: Maximum relative difference between put and call strikes
        """
        self.strike_tolerance = strike_tolerance

    def calculate_forward_prices_chunked(
        self, df: pd.DataFrame, chunk_size: int = 1000
    ) -> pd.DataFrame:
        print(
            f"Starting chunked forward price calculation with chunk size {chunk_size}"
        )

        print(
            f"Starting chunked forward price calculation with chunk size {chunk_size}"
        )

        groups = list(df.groupby(["date", "secid", "term"]))
        total_chunks = len(groups) // chunk_size + (
            1 if len(groups) % chunk_size > 0 else 0
        )

        print(f"Processing {len(groups):,} groups in {total_chunks} chunks...")

        results = []

        # Aggregate counters across all chunks
        total_stats = {
            "total_groups": 0,
            "successful_matches": 0,
            "no_puts_or_calls": 0,
            "no_valid_strikes": 0,
        }

        for i in range(0, len(groups), chunk_size):
            chunk_groups = groups[i : i + chunk_size]
            chunk_data = pd.concat(
                [group for _, group in chunk_groups], ignore_index=True
            )

            chunk_result, chunk_stats = self.calculate_forward_prices_delta_based(
                chunk_data
            )
            results.append(chunk_result)

            # Aggregate statistics
            for key in total_stats:
                total_stats[key] += chunk_stats[key]

            current_chunk = i // chunk_size + 1
            if current_chunk % 10 == 0:
                print(f"Processed {current_chunk}/{total_chunks} chunks...")

            del chunk_data, chunk_result
            gc.collect()

        # Print final aggregated statistics
        print(f"\nForward Price Calculation Summary:")
        print(f"Total groups processed: {total_stats['total_groups']:,}")
        print(
            f"Groups with successful matches: {total_stats['successful_matches']:,} ({total_stats['successful_matches']/total_stats['total_groups']*100:.1f}%)"
        )
        print(
            f"Groups missing puts or calls: {total_stats['no_puts_or_calls']:,} ({total_stats['no_puts_or_calls']/total_stats['total_groups']*100:.1f}%)"
        )
        print(
            f"Groups with no valid strikes: {total_stats['no_valid_strikes']:,} ({total_stats['no_valid_strikes']/total_stats['total_groups']*100:.1f}%)"
        )
        total_fallbacks = (
            total_stats["no_puts_or_calls"] + total_stats["no_valid_strikes"]
        )
        print(
            f"Total fallback groups: {total_fallbacks:,} ({total_fallbacks/total_stats['total_groups']*100:.1f}%)"
        )

        return pd.concat(results, ignore_index=True)

    def calculate_forward_prices_delta_based(self, df: pd.DataFrame) -> tuple:
        """Delta-based forward price calculation processing each group individually."""

        results = []
        total_groups = df.groupby(["date", "secid", "term"]).ngroups
        processed = 0

        # Counters for diagnostics
        groups_no_puts_or_calls = 0
        groups_no_valid_strikes = 0
        groups_successful_matches = 0

        # Process each group individually
        for (date, secid, term), group in df.groupby(["date", "secid", "term"]):

            # Check if group has both puts and calls
            if not (
                "P" in group["option_type"].values
                and "C" in group["option_type"].values
            ):
                fallback_result = self._calculate_forward_fallback(group)
                results.append(fallback_result)
                groups_no_puts_or_calls += 1
                processed += 1
                continue

            # Try delta-based matching
            best_pair = self._match_exact_deltas_pivot(group)

            if best_pair is None:
                fallback_result = self._calculate_forward_fallback(group)
                results.append(fallback_result)
                groups_no_valid_strikes += 1
                processed += 1
                continue

            # Calculate forward price from best pair
            risk_free_rate = group["risk_free_rate"].iloc[0]
            time_to_maturity = group["time_to_maturity_years"].iloc[0]

            forward_price = best_pair["put_strike"] + np.exp(
                risk_free_rate * time_to_maturity
            ) * (best_pair["call_premium"] - best_pair["put_premium"])

            # Calculate zero strike
            all_strikes = group["impl_strike"].values
            valid_strikes = all_strikes[all_strikes <= forward_price]
            zero_strike = (
                valid_strikes.max() if len(valid_strikes) > 0 else all_strikes.min()
            )

            # Add results to all rows in this group
            group_result = group.copy()
            group_result["forward_price"] = forward_price
            group_result["zero_strike"] = zero_strike
            group_result["matched_pairs_count"] = 1
            group_result["best_pair_premium_diff"] = best_pair["premium_diff"]

            results.append(group_result)
            groups_successful_matches += 1
            processed += 1

        # Return results and statistics
        return (
            pd.concat(results, ignore_index=True),
            {
                "total_groups": total_groups,
                "successful_matches": groups_successful_matches,
                "no_puts_or_calls": groups_no_puts_or_calls,
                "no_valid_strikes": groups_no_valid_strikes,
            },
        )

    def _apply_fallback_to_all_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fallback calculation to all groups when no matches are found."""
        print("Applying fallback method to all groups")

        def calc_fallback_for_group(group):
            return self._calculate_forward_fallback(group)

        results = []
        for (date, secid, term), group in df.groupby(["date", "secid", "term"]):
            results.append(calc_fallback_for_group(group))

        return pd.concat(results, ignore_index=True)

    def _apply_fallback_to_missing(
        self, df: pd.DataFrame, missing_mask: pd.Series
    ) -> pd.DataFrame:
        """Apply fallback calculation only to rows with missing forward prices."""
        df = df.copy()

        # Get groups that need fallback
        missing_groups = df[missing_mask][["date", "secid", "term"]].drop_duplicates()

        for _, row in missing_groups.iterrows():
            group_mask = (
                (df["date"] == row["date"])
                & (df["secid"] == row["secid"])
                & (df["term"] == row["term"])
            )
            group_data = df[group_mask]

            # Calculate fallback forward price
            underlying_price = group_data["underlying_price_crsp"].iloc[0]
            risk_free_rate = group_data["risk_free_rate"].iloc[0]
            time_to_maturity = group_data["time_to_maturity_years"].iloc[0]

            forward_price = underlying_price * np.exp(risk_free_rate * time_to_maturity)

            # Calculate zero strike
            valid_strikes = group_data["impl_strike"][
                group_data["impl_strike"] <= forward_price
            ]
            zero_strike = (
                valid_strikes.max()
                if len(valid_strikes) > 0
                else group_data["impl_strike"].min()
            )

            # Apply to all rows in group
            df.loc[group_mask, "forward_price"] = forward_price
            df.loc[group_mask, "zero_strike"] = zero_strike
            df.loc[group_mask, "best_pair_premium_diff"] = np.nan

        return df

    def _calculate_forward_fallback(self, group: pd.DataFrame) -> pd.DataFrame:
        """
        Fallback forward price calculation when no matched pairs are found.
        Uses theoretical forward based on underlying price.
        """
        underlying_price = group["underlying_price_crsp"].iloc[0]
        risk_free_rate = group["risk_free_rate"].iloc[0]
        time_to_maturity = group["time_to_maturity_years"].iloc[0]

        forward_price = underlying_price * np.exp(risk_free_rate * time_to_maturity)

        # Zero strike calculation
        valid_strikes = group["impl_strike"][group["impl_strike"] <= forward_price]
        zero_strike = (
            valid_strikes.max()
            if len(valid_strikes) > 0
            else group["impl_strike"].min()
        )

        group_result = group.copy()
        group_result["forward_price"] = forward_price
        group_result["zero_strike"] = zero_strike
        group_result["matched_pairs_count"] = 0  # Indicates fallback was used
        group_result["best_pair_premium_diff"] = np.nan

        return group_result

    def _match_exact_deltas_pivot(self, df_group):
        """Match puts and calls with identical absolute deltas using pivot."""

        df_group = df_group.copy()
        df_group["abs_delta"] = df_group["delta"].abs()

        # Pivot with abs_delta as index to match identical deltas
        pivot = df_group.pivot_table(
            index=["date", "secid", "term", "abs_delta"],
            columns="option_type",
            values=["impl_strike", "impl_premium"],
            aggfunc="first",
        )

        # Flatten column names
        pivot.columns = [f"{col[0]}_{col[1]}" for col in pivot.columns]
        pivot = pivot.reset_index()

        # Remove rows missing either puts or calls
        complete_pairs = pivot.dropna(subset=["impl_strike_C", "impl_strike_P"])

        if len(complete_pairs) == 0:
            return None

        # Apply strike tolerance filter
        complete_pairs["strike_diff"] = abs(
            complete_pairs["impl_strike_C"] - complete_pairs["impl_strike_P"]
        )
        valid_pairs = complete_pairs[
            complete_pairs["strike_diff"] <= self.strike_tolerance
        ]

        if len(valid_pairs) == 0:
            return None

        # Find pair with minimum premium difference
        valid_pairs["premium_diff"] = abs(
            valid_pairs["impl_premium_C"] - valid_pairs["impl_premium_P"]
        )
        best_pair = valid_pairs.loc[valid_pairs["premium_diff"].idxmin()]

        return {
            "put_strike": best_pair["impl_strike_P"],
            "call_strike": best_pair["impl_strike_C"],
            "put_premium": best_pair["impl_premium_P"],
            "call_premium": best_pair["impl_premium_C"],
            "premium_diff": best_pair["premium_diff"],
        }

    def analyze_strike_matching_coverage(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Fast coverage analysis using basic counting instead of nested loops.

        Returns:
            DataFrame with analysis results
        """
        puts = df[df["option_type"] == "P"]
        calls = df[df["option_type"] == "C"]

        # Count groups efficiently
        total_groups = df.groupby(["date", "secid", "term"]).ngroups
        put_groups = puts.groupby(["date", "secid", "term"]).ngroups
        call_groups = calls.groupby(["date", "secid", "term"]).ngroups

        # Estimate groups with both types (conservative estimate)
        # This avoids the expensive set operations
        groups_with_both_estimate = min(put_groups, call_groups)

        analysis = {
            "strike_tolerance": self.strike_tolerance,
            "total_groups": total_groups,
            "put_groups": put_groups,
            "call_groups": call_groups,
            "estimated_groups_with_both": groups_with_both_estimate,
            "coverage_estimate": (
                groups_with_both_estimate / total_groups if total_groups > 0 else 0
            ),
        }

        return pd.DataFrame([analysis])
