import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator
from typing import Optional

from ..utils.validation import CalculationNotPossible


class CrashProbabilityCalculator:
    """Pure crash probability calculation from prepared put options data."""

    def __init__(self):
        pass

    def calculate(
        self,
        underlying_price: float,
        delta: float,
        put_options: pd.DataFrame,
        interpolation: str = "cubic",
    ) -> tuple:
        """Core calculation of crash probability.

        Args:
            underlying_price (float): Current underlying price (S_t)
            delta (float): delta parameter
            put_options (pd.DataFrame): Must contain 'strike_price' and 'mid_price' columns
            interpolation (str): Method for slope calculation ('cubic' or 'linear')

        Returns:
            tuple: (crash_prob_linear, crash_prob_spline, put_price, put_min, put_prime,
                   underlying_price, delta_strike, put_min_strike)
        """
        delta_strike = delta * underlying_price

        # Validate input
        if put_options.empty or underlying_price <= 0:
            return (
                np.nan,  # crash_prob_linear
                np.nan,  # crash_prob_spline
                np.nan,  # put_price
                np.nan,  # put_min
                np.nan,  # put_prime
                underlying_price,
                delta_strike,
                np.nan,  # put_min_strike
            )

        # Clean and sort puts
        puts_clean = (
            put_options[["strike_price", "mid_price"]]
            .dropna()
            .sort_values("strike_price")
        )

        num_puts_used = len(puts_clean)  # Extract the count here

        if puts_clean.empty:
            return (
                np.nan,  # crash_prob_linear
                np.nan,  # crash_prob_spline
                np.nan,  # put_price
                np.nan,  # put_min
                np.nan,  # put_prime
                underlying_price,
                delta_strike,
                np.nan,  # put_min_strike
                0,  # num_puts_used
            )

        min_strike_row = puts_clean.loc[puts_clean["strike_price"].idxmin()]
        put_min = min_strike_row["mid_price"]
        put_min_strike = min_strike_row["strike_price"]

        if len(puts_clean) < 2:
            return (
                np.nan,  # crash_prob_linear
                np.nan,  # crash_prob_spline
                np.nan,  # put_price
                put_min,
                np.nan,  # put_prime
                underlying_price,
                delta_strike,
                put_min_strike,
                num_puts_used,  # This should be 1 in this case
            )

        # Calculate both linear and spline methods
        return self._calculate_both_methods(
            put_options=puts_clean,
            underlying_price=underlying_price,
            delta_strike=delta_strike,
            delta=delta,
            put_min=put_min,
            put_min_strike=put_min_strike,
            num_puts_used=num_puts_used,
        )

    def _calculate_both_methods(
        self,
        put_options: pd.DataFrame,
        underlying_price: float,
        delta_strike: float,
        delta: float,
        put_min: float,
        put_min_strike: float,
        num_puts_used: float,
    ) -> tuple:
        """Calculate using both linear and spline interpolation methods."""
        x = put_options["strike_price"].values
        y = put_options["mid_price"].values

        # Method 1: Linear interpolation
        put_price_linear = np.interp(delta_strike, x, y)

        # Calculate linear derivative using finite differences
        idx = np.searchsorted(x, delta_strike)
        idx = max(1, min(idx, len(x) - 1))
        h = x[idx] - x[idx - 1]
        put_prime_linear = (y[idx] - y[idx - 1]) / h

        # Method 2: Spline interpolation
        spline = PchipInterpolator(x, y, extrapolate=True)

        if x[0] <= delta_strike <= x[-1]:
            # Interpolation case
            put_price_spline = float(max(spline(delta_strike), 0))
            put_prime_spline = float(
                spline(delta_strike, 1)
            )  # Allow negative derivatives
        else:
            # Extrapolation case
            put_price_spline = float(max(spline(delta_strike), 0))
            put_prime_spline = float(spline(delta_strike, 1))

            # For linear method in extrapolation, use linear extrapolation
            if delta_strike < x[0]:
                slope = (y[1] - y[0]) / (x[1] - x[0])
                intercept = y[0] - slope * x[0]
            else:
                slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
                intercept = y[-1] - slope * x[-1]
            put_price_linear = max(slope * delta_strike + intercept, 0)
            put_prime_linear = slope

        # Apply crash probability formula for both methods
        crash_prob_linear = delta * (
            put_prime_linear - (put_price_linear / delta_strike)
        )
        crash_prob_spline = delta * (
            put_prime_spline - (put_price_spline / delta_strike)
        )

        return (
            crash_prob_linear,
            crash_prob_spline,
            put_price_linear,  # Use linear price as the main price
            put_min,
            put_prime_linear,  # Use linear derivative as the main derivative
            underlying_price,
            delta_strike,
            put_min_strike,
            num_puts_used,
        )

    def _calculate_with_cubic_spline(
        self,
        put_options: pd.DataFrame,
        underlying_price: float,
        delta_strike: float,
        delta: float,
        put_min: float,
        put_min_strike: float,
        num_puts_used: float,
    ) -> tuple:
        """Legacy method - kept for compatibility but not used in main flow."""
        x = put_options["strike_price"].values
        y = put_options["mid_price"].values
        spline = PchipInterpolator(x, y, extrapolate=True)

        # Compute first derivative
        if x[0] <= delta_strike <= x[-1]:
            put_price = float(max(spline(delta_strike), 0))
            put_prime = float(spline(delta_strike, 1))  # Allow negative derivatives
            spline_price = put_price
            spline_prime = put_prime
        else:
            # use Spline for extrapolation
            spline_price = float(max(spline(delta_strike), 0))
            spline_prime = float(spline(delta_strike, 1))

            # Linear extrapolation using last two points
            if delta_strike < x[0]:
                slope = (y[1] - y[0]) / (x[1] - x[0])
                intercept = y[0] - slope * x[0]
            else:
                slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
                intercept = y[-1] - slope * x[-1]
            put_price = max(slope * delta_strike + intercept, 0)
            put_prime = slope

        return self._apply_formula(
            put_price=put_price,
            put_prime=put_prime,
            underlying_price=underlying_price,
            delta_strike=delta_strike,
            delta=delta,
            put_min=put_min,
            put_min_strike=put_min_strike,
            spline_price=spline_price,
            spline_prime=spline_prime,
            num_puts_used=num_puts_used,
        )

    def _apply_formula(
        self,
        underlying_price: float,
        put_price: float,
        put_prime: float,
        delta_strike: float,
        delta: float,
        put_min: float,
        put_min_strike: float,
        spline_prime: float,
        spline_price: float,
        num_puts_used: float,
    ) -> tuple:
        """Apply the crash probability formula with bounds checking."""
        crash_prob_linear = delta * (put_prime - (put_price / delta_strike))
        crash_prob_spline = delta * (spline_prime - (spline_price / delta_strike))
        return (
            crash_prob_linear,
            crash_prob_spline,
            put_price,
            put_min,
            put_prime,
            underlying_price,
            delta_strike,
            put_min_strike,
            num_puts_used,
        )
