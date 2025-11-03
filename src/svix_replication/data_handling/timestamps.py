from functools import cache

import pandas as pd
import pandas_market_calendars as mcal
from typing import Union


class TimestampAdjuster:
    """Adjusts option timestamps to account for market hours and trading days.

    Handles conversion of option dates and expiration dates to proper market
    close timestamps, accounting for weekends, holidays, and historical
    market hour changes. Times are based on the NYSE and are used as a proxy
    for the CBOE

    Returns:
        TimestampAdjuster: An instance for adjusting option timestamps.
    """

    # Class variable
    nyse = mcal.get_calendar("NYSE")

    def adjust_option_timestamp(self, df: pd.DataFrame):
        """Adjusts option timestamps in DataFrame to market close times.

        Converts option dates and expiration dates to proper timestamps that
        account for market closing times, weekend adjustments, and holidays.
        This function is the pipeline, that orchestrates the helper functions.

        Args:
            df (pd.DataFrame): DataFrame containing option data with 'date' and
                             'exdate' columns that need timestamp adjustment.

        Returns:
            pd.DataFrame: DataFrame with added columns:
                        - 'date_timestamp': Market close time for option date
                        - 'adjusted_exdate': Adjusted expiration date
                        - 'adjusted_exdate_timestamp': Market close time for expiration
        """
        # Get trading schedule for the time frame
        schedule = self._get_expiration_period_schedule(df)
        trading_days = set(schedule.index.normalize().tz_localize(None))

        # Map closing time for the dates once
        close_map = self._build_maps(
            dates=df["date"].dt.normalize().unique(),
            trading_days=trading_days,
            for_expiry=False,
        )
        df["date_timestamp"] = (
            df["date"].dt.normalize().map(close_map).dt.tz_localize(None)
        )

        # Map closing time, as well as adjusted date once
        expiry_date_map, expiry_ts_map = self._build_maps(
            dates=df["exdate"].dt.normalize().unique(),
            trading_days=trading_days,
            for_expiry=True,
        )
        df["adjusted_exdate"] = df["exdate"].map(expiry_date_map)

        # Error handling for data-type problems after building mapping
        mapped_expiry_ts = df["exdate"].map(expiry_ts_map)
        # Convert to datetime if needed and handle any issues
        if not pd.api.types.is_datetime64_any_dtype(mapped_expiry_ts):
            mapped_expiry_ts = pd.to_datetime(mapped_expiry_ts, errors="coerce")

        df["adjusted_exdate_timestamp"] = mapped_expiry_ts.dt.tz_localize(None)

        return df

    @staticmethod
    @cache
    def _get_market_close_time(date: pd.Timestamp) -> pd.Timestamp:
        """Gets the market close time for a specific date.

        Attempts to retrieve actual NYSE market hours from the calendar,
        with fallback to historical closing time rules based on date ranges.

        Args:
            date (pd.Timestamp): The date for which to get market close time.

        Returns:
            pd.Timestamp: Market close timestamp for the given date, including
                         timezone information from NYSE schedule or historical rules.
        """
        date = pd.Timestamp(date).normalize()

        try:
            # Try to get actual market hours
            schedule = TimestampAdjuster.nyse.schedule(start_date=date, end_date=date)
            if not schedule.empty:
                return schedule.iloc[0]["market_close"]
        except Exception:
            pass

        # Fallback to historical close rules
        if date <= pd.Timestamp("2008-01-01"):
            return date + pd.Timedelta(hours=16)
        elif date <= pd.Timestamp("2010-01-01"):
            return date + pd.Timedelta(hours=16, minutes=30)
        return date + pd.Timedelta(hours=15, minutes=59)

    def _get_expiration_period_schedule(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get trading days for the relevant expiration period"""
        start_date = df["date"].min() - pd.Timedelta(days=30)
        end_date = df["exdate"].max() + pd.Timedelta(days=30)
        return self.nyse.schedule(start_date=start_date, end_date=end_date)

    def _build_maps(
        self,
        dates: list[pd.Timestamp],
        trading_days: set[pd.Timestamp],
        for_expiry: bool,
    ) -> Union[
        dict[pd.Timestamp, pd.Timestamp],
        tuple[dict[pd.Timestamp, pd.Timestamp], dict[pd.Timestamp, pd.Timestamp]],
    ]:
        """Builds mapping to give back timestamp for dates and exdates.

        Args:
            dates (list[pd.Timestamp]): Current date.
            trading_days (set[pd.Timestamp]): Set of dates, which are not holidays.
            for_expiry (bool): Flags if the calculation is for a single date, or an date - exdate combination

        Returns:
            Union[dict[pd.Timestamp, pd.Timestamp], tuple[dict[pd.Timestamp, pd.Timestamp], dict[pd.Timestamp, pd.Timestamp]]]:
                If for_expiry=False: dictionary mapping dates to market close timestamps.
                If for_expiry=True: tuple of (date_map, timestamp_map) for expiration handling.
        """
        unique_dates = pd.DatetimeIndex(dates).normalize().unique()

        # If it is no expiry, give back the closing day of the required day
        if not for_expiry:
            return {
                dt: TimestampAdjuster._get_market_close_time(dt) for dt in unique_dates
            }

        # If it is an expiry, start checking for saturday expiries and adjust them appropriately by shift it back to the last previous working day.
        expiry_date_map: dict[pd.Timestamp, pd.Timestamp] = {}
        expiry_ts_map: dict[pd.Timestamp, pd.Timestamp] = {}

        for dt in unique_dates:
            if dt in trading_days:
                # Day is a valid trading day, get closing time
                ts = TimestampAdjuster._get_market_close_time(dt)
                expiry_date_map[dt] = dt
                expiry_ts_map[dt] = ts
            else:
                # Not a trading day (weekend or holiday), shift to last valid trading day, max 8 days
                adj_date, adj_ts = self._adjust_nontrading_expiry(
                    exdate=dt, trading_days=trading_days
                )
                expiry_date_map[dt] = adj_date
                expiry_ts_map[dt] = adj_ts

        return expiry_date_map, expiry_ts_map

    def _adjust_nontrading_expiry(
        self, exdate: pd.Timestamp, trading_days: set
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Handle non-trading day expiration by finding the last trading day"""
        # Find last trading day before expiration (max 7 days back)
        for days_back in range(1, 8):
            prev_day = exdate - pd.Timedelta(days=days_back)
            if prev_day in trading_days:
                close_time = TimestampAdjuster._get_market_close_time(prev_day)
                return prev_day, close_time

        # Fallback (should theoretically never happen)
        return exdate.normalize(), exdate.replace(hour=16, minute=0)

    def _adjust_saturday_expiry(
        self, exdate: pd.Timestamp, trading_days: set
    ) -> tuple[pd.Timestamp, pd.Timestamp]:
        """Handle Saturday expiration by finding the last trading day"""
        friday = exdate.normalize() - pd.Timedelta(days=1)

        if friday in trading_days:
            # Standard Friday expiration
            close_time = TimestampAdjuster._get_market_close_time(friday)
            return friday, close_time

        # Find last trading day before expiration (max 7 days back)
        for days_back in range(1, 8):
            prev_day = friday - pd.Timedelta(days=days_back)
            if prev_day in trading_days:
                close_time = TimestampAdjuster._get_market_close_time(prev_day)
                return prev_day, close_time

        # Fallback (should theoretically never happen)
        return exdate.normalize(), exdate.replace(hour=16, minute=0)

        # for dt in unique_dates:
        # if dt.weekday() != 5:
        #     ts = TimestampAdjuster._get_market_close_time(dt)
        #     expiry_date_map[dt] = dt
        #     expiry_ts_map[dt] = ts
        # else:
        #     # Handling of exdate being saturday (most of the time)
        #     adj_date, adj_ts = self._adjust_nontrading_expiry(dt, trading_days)
        #     expiry_date_map[dt] = adj_date
        #     expiry_ts_map[dt] = adj_ts
