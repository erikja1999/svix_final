import holidays
import pandas as pd
import pandas_market_calendars as mcal


class HolidayFilter:

    def __init__(self):
        self.nyse = mcal.get_calendar("NYSE")

        # Configured historical periods
        self.historical_periods = {
            "pre_2008": {
                "end_date": pd.Timestamp("2008-03-05"),
                "close_delta": pd.Timedelta(hours=16, minutes=15),
            },
            "transition": {
                "start_date": pd.Timestamp("2008-03-06"),
                "end_date": pd.Timestamp("2009-07-29"),
                "close_delta": pd.Timedelta(hours=16),
            },
            "current": {
                "start_date": pd.Timestamp("2009-07-30"),
                "close_delta": pd.Timedelta(hours=15, minutes=59),
            },
        }

    def _handle_holidays(
        self, df_options: pd.DataFrame, df_yield_curves: pd.DataFrame
    ) -> pd.DataFrame:
        """Checks US holidays and only includes holidays if there is option and at the same time yield curve data.

        Args:
            df (pd.DataFrame, needed): Option DataFrame. Defaults to pd.DataFrame.
            df_yield_curves (_type_, needed): Yield Curve DataFrame. Defaults to pd.DataFrame.

        Returns:
            pd.DataFrame: Sorted DataFrame
        """

        original_entries = len(df_options["date"])

        # Get unique years from option data
        unique_years = df_options["date"].dt.year.unique()

        # Get holidays based on NYSE and convert to appropriate date format
        nyse_holidays = holidays.NewYorkStockExchange(years=unique_years.tolist())
        holiday_dates = pd.to_datetime(list(nyse_holidays.keys()))

        # Create helper columns
        df_options["date_holiday"] = (
            df_options["date"].dt.floor("D").isin(holiday_dates)
        )

        # Create mask for holiday filtering and yield data availability, and apply it
        mask = ~df_options["date_holiday"] & df_options["date"].isin(
            df_yield_curves.index
        )
        df_holiday_adjusted = df_options[mask].copy()

        # Results
        print(f"    Original entries: {original_entries:,}")
        print(f"    NYSE holidays removed: {df_options["date_holiday"].sum():,}")
        print(
            f"    Entries without yields removed: {len(df_options[~df_options['date_holiday']]) - len(df_holiday_adjusted):,}"
        )
        print(f"    Final valid entries: {len(df_holiday_adjusted):,}")

        return df_holiday_adjusted
