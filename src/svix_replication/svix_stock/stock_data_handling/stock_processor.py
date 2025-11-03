import pandas as pd
import numpy as np
from typing import Optional, List
import gc


from ...config import ReplicationConfig
from ...data_handling import DataPaths
from ...data_handling.timestamps import TimestampAdjuster
from ...calculations import RiskFreeRate
from .stock_index_mapper import StockIndexMapper


class StockDataProcessor:
    """Orchestrates the different processing steps"""

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths,
    ):
        self.adjust = TimestampAdjuster()
        self.stock_index_mapper = StockIndexMapper()
        self.risk_free_calculator = RiskFreeRate(config, paths)

    def merge_stock_with_membership(
        stock_data: pd.DataFrame, membership_data: pd.DataFrame
    ) -> pd.DataFrame:
        """Merge daily stock data with S&P 500 membership periods."""
        print("\nMerging Stock Data with S&P 500 Membership")
        print("-" * 50)

        # Merge on PERMNO
        merged = stock_data.merge(membership_data, on="permno", how="left")

        # Filter for active membership periods
        valid_membership = (merged["date"] >= merged["index_member_start_date"]) & (
            merged["date"] <= merged["index_member_end_date"].fillna(pd.Timestamp.max)
        )

        result = merged[valid_membership].copy()

        print(f"✓ Membership Filter Results:")
        print(f"  • Before filter: {len(merged):,} records")
        print(f"  • After filter: {len(result):,} records")
        print(f"  • S&P 500 coverage: {len(result)/len(merged)*100:.1f}%")

        return result

    def merge_additional_info(
        self,
        stock_with_ids: pd.DataFrame,
        total_market_cap: Optional[pd.DataFrame] = None,
        book_to_market: Optional[pd.DataFrame] = None,
        sp500_constiuent: Optional[pd.DataFrame] = None,
        compustat_data: Optional[pd.DataFrame] = None,
        compustat_data_monthly: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Merge additional information like total market cap and book-to-market ratios
        with the stock data that already has identifiers.

        Args:
            stock_with_ids: DataFrame with stock data including secid, gvkey, permno
            total_market_cap: DataFrame with date and total_index_value columns
            book_to_market: DataFrame with gvkey, date, and bm (book-to-market) columns

        Returns:
            DataFrame with additional information merged
        """
        df = stock_with_ids.copy()

        # Merge total market capitalization data
        if total_market_cap is not None and len(total_market_cap) > 0:

            # Ensure date columns are datetime
            df["date"] = pd.to_datetime(df["date"])
            total_market_cap["date"] = pd.to_datetime(total_market_cap["date"])

            # Merge on date (left join to keep all stock records)
            df = df.merge(
                total_market_cap[["date", "total_index_value"]], on="date", how="left"
            )

            # Calculate individual stock weight in index (if shares_outstanding exists)
            if (
                "shares_outstanding_crsp" in df.columns
                and "price_close_crsp" in df.columns
            ):
                # Calculate individual market cap
                df["market_cap_crsp"] = (
                    df["price_close_crsp"].abs() * df["shares_outstanding_crsp"]
                )

        # Merge book-to-market ratios
        if (
            book_to_market is not None
            and len(book_to_market) > 0
            and "gvkey" in df.columns
        ):
            # Ensure date columns are datetime
            book_to_market["date"] = pd.to_datetime(book_to_market["date"])

            # For book-to-market, we need to handle the timing properly
            # BM ratios are typically published with a lag, so we use as-of joining
            df_sorted = df.sort_values(["gvkey", "date"])
            bm_sorted = book_to_market.sort_values(["gvkey", "date"])

            # Use merge_asof to get the most recent BM ratio as of each date
            df = pd.merge_asof(
                df_sorted,
                bm_sorted[["gvkey", "date", "bm"]],
                on="date",
                by="gvkey",
                direction="backward",  # Use most recent available BM ratio
                suffixes=("", "_bm"),
            )

            # Sort back to original order
            df = df.sort_values(["date", "secid"])

        # Merge sp500 constituents
        if (
            sp500_constiuent is not None
            and len(sp500_constiuent) > 0
            and "permno" in df.columns
        ):
            # Ensure date columns are datetime
            df["date"] = pd.to_datetime(df["date"])
            sp500_constiuent["index_member_start_date"] = pd.to_datetime(
                sp500_constiuent["index_member_start_date"]
            )
            sp500_constiuent["index_member_end_date"] = pd.to_datetime(
                sp500_constiuent["index_member_end_date"]
            )

            # Merge on date (left join to keep all stock records)
            df = df.merge(sp500_constiuent, on="permno", how="left")

        # Merge Compustat data (shares outstanding and price)
        if (
            compustat_data is not None
            and len(compustat_data) > 0
            and "gvkey" in df.columns
        ):
            # Ensure date columns are datetime
            compustat_data["date"] = pd.to_datetime(compustat_data["date"])

            # Merge on gvkey and date
            df = df.merge(
                compustat_data[
                    [
                        "date",
                        "gvkey",
                        "shares_outstanding_compustat",
                        "price_close_compustat",
                        "market_cap_compustat",
                    ]
                ],
                on=["date", "gvkey"],
                how="left",
            )

        # Merge Monthly Compustat data (broadcast monthly values to each day in the month)
        if (
            compustat_data_monthly is not None
            and len(compustat_data_monthly) > 0
            and "gvkey" in df.columns
        ):

            # Ensure date columns are datetime
            compustat_data_monthly["date"] = pd.to_datetime(
                compustat_data_monthly["date"]
            )

            # Create year-month column for matching
            df["year_month"] = df["date"].dt.to_period("M")
            compustat_data_monthly["year_month"] = compustat_data_monthly[
                "date"
            ].dt.to_period("M")

            # Merge on gvkey and year_month (this broadcasts monthly values to all days in that month)
            df = df.merge(
                compustat_data_monthly[
                    [
                        "year_month",
                        "gvkey",
                        "month",
                        "shares_outstanding_compustat_monthly",
                        "price_close_compustat_monthly",
                        "return_monthly_compustat",
                        "market_cap_compustat_monthly",
                    ]
                ],
                on=["year_month", "gvkey"],
                how="left",
                suffixes=(
                    "",
                    "_monthly_dup",
                ),  # Handle potential duplicate column names
            )

            # Clean up the temporary year_month column
            df = df.drop("year_month", axis=1)
            compustat_data_monthly = compustat_data_monthly.drop("year_month", axis=1)

        # Print summary of added columns
        added_cols = []
        if "total_index_value" in df.columns:
            added_cols.append("total_index_value")
        if "market_cap" in df.columns:
            added_cols.append("market_cap")
        if "bm" in df.columns:
            added_cols.append("bm")
        if "index_member_start_date" in df.columns:
            added_cols.append("index_member_*")
        if "shares_outstanding_compustat" in df.columns:
            added_cols.append("compustat_*")

        return df

    def merge_options_with_stock_base_chunked(
        self,
        options: pd.DataFrame,
        base: pd.DataFrame,
        index_svix: pd.DataFrame,
        chunk_size: int = 1000000,
    ) -> pd.DataFrame:
        """
        Merge options data with stock base data in chunks to avoid memory issues.
        """

        # Pre-filter options to only valid SECIDs to reduce dataset size
        valid_secids = base["secid"].dropna().unique()
        options_filtered = options[options["secid"].isin(valid_secids)].copy()

        # Prepare base data once
        base_prep = base.dropna(subset=["secid"]).copy()
        base_prep["secid"] = base_prep["secid"].astype("int32")
        base_prep["date"] = pd.to_datetime(base_prep["date"])
        base_prep = base_prep.drop_duplicates(["date", "secid"], keep="last")

        # Process in chunks
        results = []
        total_chunks = len(options_filtered) // chunk_size + 1

        print(
            f"Merging {len(options_filtered):,} options in {total_chunks} chunks...",
            end=" ",
        )

        for i in range(0, len(options_filtered), chunk_size):
            chunk = options_filtered.iloc[i : i + chunk_size].copy()
            chunk["secid"] = chunk["secid"].astype("int32")
            chunk["date"] = pd.to_datetime(chunk["date"])

            # Merge chunk
            merged_chunk = chunk.merge(base_prep, on=["date", "secid"], how="left")

            # Apply membership filter
            valid_membership = (
                merged_chunk["date"] >= merged_chunk["index_member_start_date"]
            ) & (
                merged_chunk["date"]
                <= merged_chunk["index_member_end_date"].fillna(pd.Timestamp.max)
            )
            merged_chunk = merged_chunk[valid_membership]

            if index_svix is not None and len(index_svix) > 0:
                # Ensure date columns are datetime
                index_svix["date"] = pd.to_datetime(index_svix["date"])

                # Rename the column explicitly during merge
                index_svix_renamed = index_svix[["date", "term", "svix"]].rename(
                    columns={"svix": "svix_index"}
                )

                merged_chunk = merged_chunk.merge(
                    index_svix_renamed,
                    left_on=["date", "term"],
                    right_on=["date", "term"],
                    how="left",
                )

            if len(merged_chunk) > 0:
                # Select final columns
                final_cols = [
                    "date",
                    "secid",
                    "term",
                    "delta",
                    "svix_index",
                    "option_type",
                    "impl_strike",
                    "impl_volatility",
                    "impl_premium",
                    "shares_outstanding_crsp",
                    "shares_outstanding_compustat",
                    "shares_outstanding_compustat_monthly",
                    "price_close_compustat",
                    "price_close_crsp",
                    "price_close_compustat_monthly",
                    "market_cap_compustat",
                    "market_cap_crsp",
                    "market_cap_compustat_monthly",
                    "return_daily_crsp",
                    "return_monthly_compustat",
                ]
                final_cols = [col for col in final_cols if col in merged_chunk.columns]

                results.append(merged_chunk[final_cols])

            # Clean up memory
            del chunk, merged_chunk
            gc.collect()

        # Combine results
        if results:
            final_result = pd.concat(results, ignore_index=True)
            final_result = final_result.sort_values(
                ["date", "secid", "term", "impl_strike"]
            )

            print(f"✓ {len(final_result):,} records")

            return final_result
        else:
            return pd.DataFrame()

    def load_volatility_surface_yearly(
        self,
        wrds_loader,
        stock_with_ids: pd.DataFrame,
        start_date: str,
        end_date: str,
        cache_manager=None,
    ) -> pd.DataFrame:
        """Load volatility surface for single year - simpler approach."""

        # For single years, use direct loading without complex incremental logic
        start_year = int(start_date[:4])
        end_year = int(end_date[:4])

        if start_year == end_year:
            # Direct WRDS query for the year
            secids = stock_with_ids["secid"].dropna().astype(int).unique().tolist()
            print(f"Loading volatility {start_year}: {len(secids):,} SECIDs")
            result = wrds_loader._load_single_year_volatility(
                secids, start_date, end_date, start_year
            )

            return result
        else:
            # Fall back to your existing incremental method for multi-year
            return self.load_volatility_surface(
                wrds_loader, stock_with_ids, start_date, end_date, cache_manager
            )

    def load_volatility_surface(
        self,
        wrds_loader,
        stock_with_ids: pd.DataFrame,
        start_date: str,
        end_date: str,
        cache_manager=None,
    ) -> pd.DataFrame:
        """Load volatility surface with incremental caching to prevent data loss."""
        total_secids = stock_with_ids["secid"].dropna().astype(int).nunique()

        print(f"\nLoading Volatility Surface Data (Optimized)")
        print(f"  • Period: {start_date} to {end_date}")
        print(f"  • Total unique SECIDs: {total_secids:,}")
        print("=" * 50)

        start_year = int(start_date[:4])
        end_year = int(end_date[:4])
        cache_key = f"volatility_surface_incremental_{start_year}_{end_year}"

        # Check existing cache and metadata
        last_completed_year = start_year - 1

        if cache_manager:
            metadata = cache_manager.get_metadata(cache_key)
            if metadata:
                last_completed_year = metadata.get(
                    "last_completed_year", start_year - 1
                )
                print(f"  Found existing cache through year {last_completed_year}")
                print(
                    f"  Cache file size: {metadata.get('cache_file_size_mb', 'unknown')} MB"
                )
            else:
                cache_info = cache_manager.get_cache_metadata(cache_key)
                if cache_info["exists"]:
                    print(
                        f"  Found existing cache without metadata: {cache_info['size_mb']:.1f} MB"
                    )
                    print(
                        "  Warning: No metadata found. Consider initializing metadata manually."
                    )

        for year in range(max(start_year, last_completed_year + 1), end_year + 1):
            year_start = max(start_date, f"{year}-01-01")
            year_end = min(end_date, f"{year}-12-31")

            # Get SECIDs for S&P 500 members during this year
            year_start_dt = pd.to_datetime(f"{year}-01-01")
            year_end_dt = pd.to_datetime(f"{year}-12-31")

            year_members = stock_with_ids[
                (
                    pd.to_datetime(stock_with_ids["index_member_start_date"])
                    <= year_end_dt
                )
                & (
                    pd.to_datetime(stock_with_ids["index_member_end_date"]).fillna(
                        pd.Timestamp.max
                    )
                    >= year_start_dt
                )
            ]

            year_secids = year_members["secid"].dropna().astype(int).unique().tolist()
            print(
                f"  Processing {year}... (filtering to {len(year_secids):,} active SECIDs)"
            )

            # Use WRDS loader for the actual query
            year_data = wrds_loader._load_single_year_volatility(
                year_secids, year_start, year_end, year
            )

            if len(year_data) > 0:
                # Append to existing cache without loading into memory
                if cache_manager:
                    if cache_manager.exists(cache_key):
                        # Use append instead of loading + concatenating
                        success = cache_manager.append(year_data, cache_key)
                        if not success:
                            print(
                                f"    Failed to append {year} data, falling back to set"
                            )
                            cache_manager.set(year_data, cache_key)
                    else:
                        # First year, just save normally
                        cache_manager.set(year_data, cache_key)

                    # Update metadata after successful save
                    cache_manager.set_metadata(
                        {
                            "last_completed_year": year,
                            "cache_file_size_mb": cache_manager.get_cache_metadata(
                                cache_key
                            )["size_mb"],
                        },
                        cache_key,
                    )

                    # Clear memory immediately
                    del year_data
                    gc.collect()
            else:
                print(f"    • {year}: No data")

        # At the end, load the final result from cache to return it
        if cache_manager:
            final_result = cache_manager.get(cache_key)
            if final_result is not None:
                print(f"\n✓ Incremental Loading Complete:")
                print(f"  • Total records: {len(final_result):,}")
                print(f"  • Unique SECIDs: {final_result['secid'].nunique():,}")

                # Clean up the incremental cache since we're done
                cache_manager.clear(cache_key)
                # Also clean up metadata
                metadata_file = cache_manager.cache_dir / f"{cache_key}_metadata.pkl"
                if metadata_file.exists():
                    metadata_file.unlink()
                print(f"  • Cleaned up incremental cache: {cache_key}")

                print("-" * 50)
                return final_result

        # If no cache manager or no data found
        return pd.DataFrame()

    def _process_rates_and_forwards(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process risk-free rates and forward prices - no chunking needed for simple calculation."""
        print("rates+forwards", end=" → ")

        df = df.sort_values(["date", "secid", "term"]).reset_index(drop=True)

        # Risk-free rates
        df = self._add_risk_free_rates_to_surface(df)

        if "time_to_maturity_years" not in df.columns:
            df["time_to_maturity_years"] = df["term"] / 365

        # Forward prices: simple vectorized calculation (no chunking)
        df = self._calculate_forward_prices(df)

        return df

    def _add_risk_free_rates_to_surface(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add risk-free rates efficiently using vectorized calculation."""
        df = df.copy()

        # Group by date to minimize curve builds
        for date, group in df.groupby("date"):
            # Get unique maturities for this date
            unique_days = group["term"].unique()

            # Calculate risk-free rates for all maturities at once
            exdates = pd.to_datetime(date) + pd.to_timedelta(unique_days, unit="D")
            rates, _ = self.risk_free_calculator.calculate(exdates, date)

            # Create mapping
            rate_map = dict(zip(unique_days, rates))

            # Apply to all rows for this date
            mask = df["date"] == date
            df.loc[mask, "risk_free_rate"] = df.loc[mask, "term"].map(rate_map)

        return df

    def _calculate_forward_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple forward price calculation using F = S * e^(rT)."""
        df = df.copy()

        # Vectorized forward price calculation
        df["forward_price"] = df["price_close_crsp"] * np.exp(
            df["risk_free_rate"] * df["time_to_maturity_years"]
        )

        # Calculate zero strikes by group
        zero_strikes = (
            df.groupby(["date", "secid", "term"])
            .apply(self._calculate_zero_strike_for_group, include_groups=False)
            .reset_index()
        )

        df = df.merge(
            zero_strikes.rename(columns={0: "zero_strike"}),
            on=["date", "secid", "term"],
            how="left",
        )

        return df

    def _calculate_zero_strike_for_group(self, group):
        """Calculate zero strike: max(strike <= forward_price)."""
        forward_price = group["forward_price"].iloc[0]
        strikes = group["impl_strike"].values
        valid_strikes = strikes[strikes <= forward_price]
        return valid_strikes.max() if len(valid_strikes) > 0 else strikes.min()

    def get_unique_secids(self, stock_with_secids: pd.DataFrame) -> List[int]:
        """Extract unique SECIDs from already-mapped stock data."""
        return sorted(stock_with_secids["secid"].dropna().astype(int).unique().tolist())

    def optimize_memory_usage(self, df: pd.DataFrame) -> pd.DataFrame:
        """Optimize DataFrame memory usage by down-casting numeric types."""
        for col in df.select_dtypes(include=["float64"]).columns:
            df[col] = pd.to_numeric(df[col], downcast="float")

        for col in df.select_dtypes(include=["int64"]).columns:
            if col not in ["secid"]:  # Keep secid as int32 for joins
                df[col] = pd.to_numeric(df[col], downcast="integer")

        return df
