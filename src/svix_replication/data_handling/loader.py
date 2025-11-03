from datetime import datetime
from typing import Optional, Union

import pandas as pd

from ..config import ReplicationConfig
from .paths import DataPaths


class DataLoader:
    def __init__(
        self,
        replication_config: Optional[ReplicationConfig] = None,
        data_paths: Optional[DataPaths] = None,
        wrds_loader=None,
    ):
        self.config = replication_config or ReplicationConfig.default()
        self.paths = data_paths or DataPaths.default()
        self._start_date = None
        self._end_date = None
        self._raw_options = None
        self._raw_underlying = None
        self._raw_yield_curve = None
        self.wrds_loader = wrds_loader

    @property
    def start_date(self) -> Optional[datetime]:
        return self._start_date or self._parse_date(self.paths.start_date)

    @property
    def end_date(self) -> Optional[datetime]:
        return self._end_date or self._parse_date(self.paths.end_date)

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        return (
            self._load_options(),
            self._load_underlying(),
            self._load_yield_curves(),
        )

    def set_dates(
        self,
        start: Optional[Union[str, datetime]] = None,
        end: Optional[Union[str, datetime]] = None,
    ):
        """Set dates (strings or datetime objects)"""
        self._start_date = self._parse_date(start) if start else None
        self._end_date = self._parse_date(end) if end else None
        self._raw_options = None  # Reset cache

    def _parse_date(self, date: Optional[Union[str, datetime]]) -> Optional[datetime]:
        """Convert string or datetime to datetime"""
        if date is None:
            return None
        return pd.to_datetime(date) if isinstance(date, str) else date

    def _get_years_range(self, start_date: datetime, end_date: datetime) -> list:
        """Get list of years between start and end dates (inclusive)"""
        start_year = start_date.year
        end_year = end_date.year
        return list(range(start_year, end_year + 1))

    def _load_options(self) -> pd.DataFrame:
        """Load options data from WRDS year by year"""
        if self.wrds_loader is None:
            raise ValueError("WRDSLoader instance is required for _load_options()")

        try:
            # Determine date range
            start_date = self.start_date
            end_date = self.end_date

            if start_date is None or end_date is None:
                raise ValueError("Start and end dates must be set for WRDS loading")

            # Get years to load
            years = self._get_years_range(start_date, end_date)
            print(f"Loading options data for years: {years}")

            all_dfs = []

            # Load data year by year
            for year in years:
                print(f"    Loading options for year {year}...")

                # Define year boundaries
                year_start = max(start_date, datetime(year, 1, 1))
                year_end = min(end_date, datetime(year, 12, 31))

                try:
                    # Load options for this year using WRDS
                    year_df = self.wrds_loader._load_single_year_option_prices(
                        year_start=year_start.strftime("%Y-%m-%d"),
                        year_end=year_end.strftime("%Y-%m-%d"),
                        year=year,
                        secid=108105,  # Hardcoded or make it configurable
                    )

                    if not year_df.empty:
                        all_dfs.append(year_df)
                        print(f"        Loaded {len(year_df):,} records for {year}")
                    else:
                        print(f"        No data found for {year}")

                except Exception as year_error:
                    print(f"        Error loading {year}: {str(year_error)}")
                    continue

            if not all_dfs:
                raise ValueError("No options data loaded from WRDS")

            # Combine all years
            df = pd.concat(all_dfs, ignore_index=True)
            print(f"    Total records loaded: {len(df):,}")

            # Ensure columns are properly mapped
            if hasattr(self.config, "cols_mapping_options"):
                df.rename(columns=self.config.cols_mapping_options, inplace=True)

            # Convert date columns to datetime if not already
            if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(
                df["date"]
            ):
                df["date"] = pd.to_datetime(df["date"])
            if "exdate" in df.columns and not pd.api.types.is_datetime64_any_dtype(
                df["exdate"]
            ):
                df["exdate"] = pd.to_datetime(df["exdate"])

            # Set default dates if not provided
            start_date = self.start_date or df["date"].min()
            end_date = self.end_date or df["date"].max()

            # Validate date range
            if start_date > end_date:
                raise ValueError("start_date cannot be after end_date")

            # Cut to specified date range
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()

            # Ensure numeric columns are numeric
            numeric_cols = ["bid", "offer"]
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")

            print(f"    Successfully loaded: {len(df):,}")
            print(f"    Date range: {df['date'].min()} to {df['date'].max()}")
            print(f"    Unique trading dates: {df['date'].nunique()}")
            if "option_type" in df.columns:
                print(f"    Call options: {len(df[df['option_type'] == 'C']):,}")
                print(f"    Put options: {len(df[df['option_type'] == 'P']):,}")

            return df

        except Exception as e:
            print(f"Error loading options data: {str(e)}")
            raise

    def _load_underlying(self) -> pd.DataFrame:
        """Load underlying data from WRDS"""
        if self.wrds_loader is None:
            raise ValueError("WRDSLoader instance is required for _load_underlying()")

        try:
            # Determine date range
            start_date = self.start_date
            end_date = self.end_date

            if start_date is None or end_date is None:
                raise ValueError("Start and end dates must be set for WRDS loading")

            print(f"Loading underlying data from {start_date} to {end_date}")

            # Load underlying data using WRDS
            df = self.wrds_loader._load_underlying_wrds(
                start_date=start_date, end_date=end_date
            )

            # Ensure columns are properly mapped
            if hasattr(self.config, "cols_mapping_underlying"):
                df.rename(columns=self.config.cols_mapping_underlying, inplace=True)

            # Ensure we have required columns
            if "date" not in df.columns:
                raise ValueError("Date column not found in underlying price data")
            if "underlying_price" not in df.columns:
                raise ValueError("Price column not found in underlying price data")

            # Convert date to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                df["date"] = pd.to_datetime(df["date"])

            # Ensure price is numeric
            df["underlying_price"] = pd.to_numeric(
                df["underlying_price"], errors="coerce"
            )

            # Remove any rows with missing prices
            df = df.dropna(subset=["underlying_price"]).copy()

            # Keep only required columns
            required_cols = ["date", "underlying_price"]
            if "underlying_return" in df.columns:
                required_cols.append("underlying_return")

            available_cols = [col for col in required_cols if col in df.columns]
            df = df[available_cols].copy()

            # Sort by date
            df = df.sort_values("date").reset_index(drop=True)

            # Set default dates if not provided
            start_date = self.start_date or df["date"].min()
            end_date = self.end_date or df["date"].max()

            # Validate date range
            if start_date > end_date:
                raise ValueError("start_date cannot be after end_date")

            # Cut to specified date range
            df = df[(df["date"] >= start_date) & (df["date"] <= end_date)].copy()

            # Remove duplicates (keep last price for each date)
            df = df.drop_duplicates(subset=["date"], keep="last")

            # Set index
            df = df.set_index("date").sort_index()

            print(f"    Underlying records: {len(df):,}")

            return df

        except Exception as e:
            print(f"Error loading underlying price data: {str(e)}")
            raise

    def _load_yield_curves(self):
        """Loads and processes the Daily Treasury Par Yield Curve Rates from a CSV file.

        Returns:
            pd.DataFrame: df for yield curves with standardized column names and date index.
        """

        # Import of Daily Treasury Par Yield Curve Rates
        df = pd.read_csv(self.paths.yield_curve)

        # Parse date column
        df["Date"] = pd.to_datetime(
            df["Date"],
            format=self.paths.date_format_yield_curves,
            errors="raise",
        )

        # Set and sort index
        df = (
            df.rename(columns=self.config.cols_mapping_treasury)
            .set_index("date")
            .sort_index()
        )

        # Set default dates if not provided
        start_date = self.start_date or df.index.min()
        end_date = self.end_date or df.index.max()

        # Validate date range
        if start_date > end_date:
            raise ValueError("start_date cannot be after end_date")

        # Cut to specified date range
        df = df.loc[start_date:end_date].copy()

        # Delete Rows with less then 3 entries (needed for interpolation)
        df_yield_curves = df.dropna(thresh=3).dropna(how="all")

        # Print results
        print(f"    Successfully loaded records {len(df):,}")

        return df_yield_curves
