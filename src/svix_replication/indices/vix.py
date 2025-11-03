import pandas as pd
import numpy as np

from .helper_calcs import IndexHelper


class VIXCalculator:
    def __init__(self):
        self.helper = IndexHelper()

    def single_term_vix(
        self,
        df: pd.DataFrame,
        time_to_maturity: float,
        forward_price: float,
        zero_strike: float,
        risk_free_rate: float,
    ) -> tuple[float, float, float]:

        # Calculate strike contribution
        strike_contribution_vix, stats_contribution_vix = self._strike_contribution_vix(
            df
        )

        # Forward Adjustment Term
        adjustment_term = (1 / time_to_maturity) * (
            (forward_price / zero_strike) - 1
        ) ** 2

        # Normalization
        norm_factor = (2 * np.exp(risk_free_rate * time_to_maturity)) / time_to_maturity

        # Calculation of single term VIX
        single_term_vix = norm_factor * strike_contribution_vix - adjustment_term

        self.helper._validate_result(single_term_vix)

        return (
            single_term_vix,
            adjustment_term,
            norm_factor,
            strike_contribution_vix,
            stats_contribution_vix,
        )

    def _strike_contribution_vix(self, df: pd.DataFrame) -> float:

        # Making sure DataFrame is sorted by strike again
        df = df.sort_values("strike_price").copy()

        # Calculate strike contribution
        df["strike_contribution_vix"] = (
            df["delta_strike"] / (df["strike_price"] ** 2)
        ) * df["mid_price"]

        # Sum the contribution
        total = df["strike_contribution_vix"].sum()
        stats = self.helper._descriptive_contribution_stats(
            df, column_name="strike_contribution_vix"
        )

        return total, stats
