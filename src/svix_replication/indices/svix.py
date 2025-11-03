import pandas as pd
import numpy as np

from .helper_calcs import IndexHelper


class SVIXCalculator:
    def __init__(self):
        self.helper = IndexHelper()

    def single_term_svix(
        self,
        df: pd.DataFrame,
        time_to_maturity: float,
        forward_price: float,
        zero_strike: float,
        risk_free_rate: float,
    ):

        # Variables
        underlying_price = df["underlying_price"].iloc[0]

        # Strike Contribution
        strike_contribution_svix, stats_contribution_svix = (
            self._strike_contribution_svix(df)
        )

        # Adjustment Term
        adjustment_term = (1 / time_to_maturity) * (
            (forward_price / zero_strike) - 1
        ) ** 2

        # Normalization factor
        norm_factor = 2 / (
            time_to_maturity
            * underlying_price**2
            * np.exp(risk_free_rate * time_to_maturity)
        )

        # Calculation of single term VIX
        single_term_svix = norm_factor * strike_contribution_svix - adjustment_term

        self.helper._validate_result(single_term_svix)

        return (
            single_term_svix,
            adjustment_term,
            norm_factor,
            strike_contribution_svix,
            stats_contribution_svix,
        )

    def _strike_contribution_svix(self, df: pd.DataFrame):
        df = df.sort_values("strike_price").copy()
        df["strike_contribution_svix"] = df["delta_strike"] * df["mid_price"]

        total = df["strike_contribution_svix"].sum()
        stats = self.helper._descriptive_contribution_stats(
            df, column_name="strike_contribution_svix"
        )

        return total, stats
