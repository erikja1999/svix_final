import pandas as pd
import numpy as np

from ..utils import CalculationNotPossible


def _get_price_at(
    df_underlying: pd.DataFrame,
    date: pd.Timestamp,
) -> float:
    """
    Return the level at `target`; if missing, linearly interpolate between
    the nearest dates before and after.
    """

    # Exact match
    if date in df_underlying.index:
        return df_underlying.loc[date, "underlying_price"]

    # Ensure sorted index
    idx = df_underlying.index
    before = idx[idx <= date].max()
    after = idx[idx >= date].min()

    if pd.isna(before) or pd.isna(after):
        reason = "No data to bracket for interpolation"
        raise CalculationNotPossible(reason, severe=False)

    # Interpolation for not exact matches
    p0 = df_underlying.loc[before, "underlying_price"]
    p1 = df_underlying.loc[after, "underlying_price"]
    # linear weight
    w = (date - before) / (after - before)
    return p0 + w * (p1 - p0)


def market_return(
    df_underlying: pd.DataFrame,
    date: pd.Timestamp,
    const_maturity_date: int,
) -> float:
    """
    Compute the simple market return from `date` to `date + horizon_days`,
    interpolating underlying levels if needed.
    """
    # underlying price at the date
    try:
        price_date = _get_price_at(df_underlying, date)
    except Exception as e:
        raise CalculationNotPossible(f"Cannot get market rate: {e}")

    # underlying price at term date
    try:
        price_term_date = _get_price_at(df_underlying, const_maturity_date)
    except Exception as e:
        raise CalculationNotPossible(f"Cannot get market rate: {e}")

    return np.log(price_term_date / price_date)
