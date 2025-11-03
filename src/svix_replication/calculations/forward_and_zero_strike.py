import pandas as pd
import numpy as np


from ..utils import SkipLogger, CalculationNotPossible
from .time_parameter import TimeParameters


class ForwardAndZeroStrike:
    def __init__(self):
        self.skip_logger = SkipLogger()
        self.timing = TimeParameters()

    def calculate(
        self,
        df: pd.DataFrame,
        risk_free_rate: float,
        time_to_maturity_years: int,
    ):
        # Keep only rows with both call & put mid quotes
        mask = df["call_mid_price"].notna() & df["put_mid_price"].notna()
        sub = df.loc[mask]

        # Liquidity check
        if len(sub) < 3:
            reason = f"Forward Calculation: Found < 3 paired quotes."
            raise CalculationNotPossible(reason, severe=True)

        # Absolute call–put diff and ATM strike (tie-break: lower strike)
        diff = (sub["call_mid_price"] - sub["put_mid_price"]).abs()
        atm_row = sub.loc[diff.idxmin()]
        atm_strike = atm_row["strike_price"]
        call_mid, put_mid = atm_row[["call_mid_price", "put_mid_price"]]

        # Forward price
        forward_price = atm_strike + np.exp(risk_free_rate * time_to_maturity_years) * (
            call_mid - put_mid
        )

        # Zero strike
        zero_strike = df.loc[df["strike_price"] <= forward_price, "strike_price"].max()

        # CBOE check: K₀ option quotes must exist and bid ≤ ask
        matches = df.loc[df["strike_price"] == zero_strike]
        if matches.empty:
            reason = "Forward Calculation: No zero strike."
            raise CalculationNotPossible(reason, severe=True)
        row_k0 = matches.iloc[-1]

        # rename these to match actual column names
        call_mid = row_k0["call_mid_price"]
        put_mid = row_k0["put_mid_price"]
        call_bid = row_k0["call_bid"]
        call_offer = row_k0["call_offer"]
        put_bid = row_k0["put_bid"]
        put_offer = row_k0["put_offer"]

        bad_option_na = pd.isna(call_mid) or pd.isna(put_mid)
        bad_option_bid_offer = (call_bid > call_offer) | (put_bid > put_offer)
        if bad_option_na:
            reason = "Forward Calculation: Invalid zero strike quotes (call_mid or put_mid is null)."
            raise CalculationNotPossible(reason, severe=True)

        if bad_option_bid_offer:
            reason = "Forward Calculation: Invalid zero strike quotes (bid > offer)"
            raise CalculationNotPossible(reason, severe=True)

        return zero_strike, forward_price
