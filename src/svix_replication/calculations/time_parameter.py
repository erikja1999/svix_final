# time_parameter.py
from typing import Tuple
import pandas as pd
from ..data_handling import TimestampAdjuster


class TimeParameters:
    """Class that handles the calculation of parameters needed for calculation."""

    def __init__(self):
        self.adjuster = TimestampAdjuster()  # Initialize once

    def calculate_time_parameter(
        self, date_ts: pd.Timestamp, exdate_ts: pd.Timestamp, term: int
    ) -> tuple[
        pd.Timestamp,  # term_date
        pd.Timestamp,  # term_ts
        float,  # minutes_expiry
        float,  # tau_term (minutes_term / minutes_per_year)
        float,  # tau_expiry (minutes_expiry / minutes_per_year)
        int,  # minutes_per_year
        float,  # minutes_term
    ]:
        """Calculates necessary parameters which are used throughout the svix/vix calculations.

        Args:
            date_ts (pd.Timestamp): Date timestamp for which the index is calculated.
            exdate_ts (pd.Timestamp): Date timestamp of near of next expiry of options.
            term (int): Term timestamp for which the index is calculated (date +term).

        Returns:
            Tuple[pd.Timestamp, pd.Timestamp, float, float, int]: Returns all calculated variables.
        """
        # Get term date and timestamp
        term_date = date_ts.normalize() + pd.Timedelta(days=term)
        term_ts = self.adjuster._get_market_close_time(date=term_date)

        # Drop timezones
        def _naive(ts: pd.Timestamp) -> pd.Timestamp:
            return ts.tz_localize(None) if ts.tzinfo is not None else ts

        date_ts = _naive(date_ts)
        exdate_ts = _naive(exdate_ts)
        term_ts = _naive(term_ts)

        # Calculate minutes until expiry
        minutes_per_year = 365 * 24 * 60
        minutes_expiry = (exdate_ts - date_ts) / pd.Timedelta(minutes=1)
        minutes_term = (term_ts - date_ts) / pd.Timedelta(minutes=1)

        return (
            term_date,
            term_ts,
            minutes_expiry,
            minutes_term / minutes_per_year,
            minutes_expiry / minutes_per_year,
            minutes_per_year,
            minutes_term,
        )
