import pandas as pd
import numpy as np

from ..utils import CalculationNotPossible


class IndexHelper:
    """Utility methods for strike deltas, term interpolation, validation, and bounds."""

    def __init__(self):
        pass

    def _calculate_strike_delta(self, df: pd.DataFrame):
        """Compute price intervals between adjacent strikes.

        Args:
            df (pd.DataFrame): Option data with 'strike_price'.

        Returns:
            pd.DataFrame: Copy of df with added 'delta_strike' column.
        """
        # Sort DataFrame by strike
        df = df.copy().sort_values("strike_price").reset_index(drop=True)

        strikes = df["strike_price"]
        n = len(strikes)

        # Catch edgecase for small option set
        if n <= 1:
            df["delta_strike"] = 0.0
            return df

        # Initialize delta strike row with an empty series
        delta_strike = pd.Series(index=strikes.index, dtype=float)

        # First element
        delta_strike.iloc[0] = strikes.iloc[1] - strikes.iloc[0]

        # Last element
        if n > 1:
            delta_strike.iloc[-1] = strikes.iloc[-1] - strikes.iloc[-2]

        # Middle elements (if any exist)
        if n > 2:
            delta_strike.iloc[1:-1] = (
                strikes.iloc[2:].values - strikes.iloc[:-2].values
            ) / 2

        # Add new row
        df["delta_strike"] = delta_strike

        return df

    def _descriptive_delta_stats(self, df: pd.DataFrame) -> dict:
        """Compute descriptive statistics for delta_strike column.
        Args:
            df (pd.DataFrame): DataFrame with 'delta_strike'.
        Returns:
            dict: mean, std, min, max of delta_strike.
        """
        if "delta_strike" not in df.columns or df.empty:
            return {
                "delta_mean": None,
                "delta_std": None,
                "delta_min": None,
                "delta_max": None,
                "zero_strike_delta": None,
            }

        deltas = df["delta_strike"].dropna()

        # Get zero strike delta from C/P row
        cp_row = df[df["option_type"] == "C/P"]
        zero_strike_delta = None
        if not cp_row.empty:
            zero_strike_delta = cp_row.iloc[0].get(
                "delta_strike"
            )  # Changed from "delta" to "delta_strike"

        return {
            "delta_mean": deltas.mean(),
            "delta_std": deltas.std(),
            "delta_min": deltas.min(),
            "delta_max": deltas.max(),
            "zero_strike_delta": zero_strike_delta,
        }

    def _descriptive_contribution_stats(
        self,
        df: pd.DataFrame,
        column_name: str,
    ) -> dict:
        """Compute descriptive stats for any strike contribution column."""

        if column_name not in df.columns or df.empty or df[column_name].isnull().all():
            return {
                f"{column_name}_mean": None,
                f"{column_name}_std": None,
                f"{column_name}_min": None,
                f"{column_name}_max": None,
                f"{column_name}_q05": None,
                f"{column_name}_q25": None,
                f"{column_name}_q50": None,
                f"{column_name}_q75": None,
                f"{column_name}_q95": None,
            }

        quantiles = df[column_name].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        stats = {
            f"{column_name}_mean": df[column_name].mean(),
            f"{column_name}_std": df[column_name].std(),
            f"{column_name}_min": df[column_name].min(),
            f"{column_name}_max": df[column_name].max(),
            f"{column_name}_q05": quantiles.loc[0.05],
            f"{column_name}_q25": quantiles.loc[0.25],
            f"{column_name}_q50": quantiles.loc[0.50],
            f"{column_name}_q75": quantiles.loc[0.75],
            f"{column_name}_q95": quantiles.loc[0.95],
        }
        return stats

    def _interpolate_terms(
        self,
        minutes_near: int,
        minutes_next: int,
        minutes_term: int,
        vol_near: float,
        vol_next: float,
        time_to_maturity_near: float,
        time_to_maturity_next: float,
    ):
        """Linearly interpolate variance between two expiries and scale to term.

        Args:
            minutes_near (int): Minutes until near expiry.
            minutes_next (int): Minutes until next expiry.
            minutes_term (int): Target interpolation horizon in minutes.
            vol_near (float): Near‐term volatility.
            vol_next (float): Next‐term volatility.
            time_to_maturity_near (float): Near‐term TTM in years.
            time_to_maturity_next (float): Next‐term TTM in years.

        Returns:
            float: Annualized volatility index for the term.
        """
        minutes_year = 365 * 1440

        # Final index calculation
        weight_near = (minutes_next - minutes_term) / (minutes_next - minutes_near)
        weight_next = (minutes_term - minutes_near) / (minutes_next - minutes_near)
        total_variance = (
            time_to_maturity_near * vol_near * weight_near
            + time_to_maturity_next * vol_next * weight_next
        )

        # Catch negative total variance error
        if pd.isna(total_variance) or total_variance <= 0:
            raise CalculationNotPossible(
                "Invalid VIX/SVIX Interpolation: Total variance < 0", severe=True
            )

        index = 100 * np.sqrt(total_variance * (minutes_year / minutes_term))

        return index

    def _validate_result(self, value: float):
        """Ensure volatility result is non‐negative and not NaN.

        Args:
            value (float): Computed index value.

        Raises:
            CalculationNotPossible: If value is NaN or negative.
        """
        # Error handling
        if pd.isna(value) or value <= 0:
            raise CalculationNotPossible(
                "Invalid VIX/SVIX calculation: NaN or negative result", severe=True
            )

    def _lower_bound(
        self,
        svix_final,
        risk_free_rate_term,
        time_to_maturity_term,
    ):
        """Compute lower bound on equity variance from SVIX.

        Args:
            svix_final (float): Final SVIX index.
            risk_free_rate_term (float): Term risk‐free rate.
            time_to_maturity_term (float): Term TTM in years.

        Returns:
            float: Lower‐bound variance index in %.
        """
        return (
            (svix_final / 100) ** 2
            * np.exp(risk_free_rate_term * time_to_maturity_term)
        ) * 100
