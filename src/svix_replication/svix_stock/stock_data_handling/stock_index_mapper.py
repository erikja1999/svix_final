from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional


class StockIndexMapper:
    """Simplified, reliable mapper for stock identifiers using single-threaded processing."""

    def __init__(self):
        """Initialize mapper with simple configuration."""
        pass

    def add_identifiers(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_secid: Optional[pd.DataFrame] = None,
        df_permno_gvkey: Optional[pd.DataFrame] = None,
        verbose: bool = True,
    ) -> pd.DataFrame:
        """
        Add both SECID and GVKEY identifiers to stock base data.
        """
        if verbose:
            print(" Mapping identifiers", end=" → ")

        result = df_stock_base.copy()

        # Add SECID mapping
        if df_permno_secid is not None and len(df_permno_secid) > 0:
            secid_series = self.map_permno_to_secid(
                df_stock_base, df_permno_secid, verbose=verbose
            )
            result["secid"] = secid_series
        else:
            result["secid"] = pd.Series(dtype="Int64", index=df_stock_base.index)

        # Add GVKEY mapping
        if df_permno_gvkey is not None and len(df_permno_gvkey) > 0:
            gvkey_series = self.map_permno_to_gvkey(
                df_stock_base, df_permno_gvkey, verbose=verbose
            )
            result["gvkey"] = gvkey_series
        else:
            result["gvkey"] = pd.Series(dtype="object", index=df_stock_base.index)

        # Final summary
        if "secid" in result.columns:
            secid_coverage = result["secid"].notna().sum() / len(result)
        if "gvkey" in result.columns:
            gvkey_coverage = result["gvkey"].notna().sum() / len(result)

        print(f"SECID:{secid_coverage:.1%}, GVKEY:{gvkey_coverage:.1%}")

        return result

    def map_permno_to_secid(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_secid: pd.DataFrame,
        verbose: bool = True,
    ) -> pd.Series:
        """
        Map PERMNO to SECID using reliable single-threaded processing.
        """
        return self._map_permno_to_secid_single_threaded(
            df_stock_base, df_permno_secid, verbose
        )

    def map_permno_to_gvkey(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_gvkey: pd.DataFrame,
        verbose: bool = True,
    ) -> pd.Series:
        """
        Map PERMNO to GVKEY using reliable single-threaded processing.
        """
        return self._map_permno_to_gvkey_single_threaded(
            df_stock_base, df_permno_gvkey, verbose
        )

    def _map_permno_to_secid_single_threaded(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_secid: pd.DataFrame,
        verbose: bool,
    ) -> pd.Series:
        """
        Robust PERMNO to SECID mapping that handles all edge cases.
        """
        # Validate inputs
        if df_stock_base.empty:
            return pd.Series(dtype="Int64", index=df_stock_base.index, name="secid")

        # Prepare base data
        base = df_stock_base[["permno", "date"]].copy()
        base["date"] = pd.to_datetime(base["date"])
        base["_row_id"] = base.index
        base["permno"] = base["permno"].astype("int64")

        # Prepare mapping data with validation
        mapping = df_permno_secid.copy()

        # Remove invalid records
        mapping = mapping.dropna(subset=["permno", "secid"])

        if len(mapping) == 0:
            print("    No SECID valid mapping records")
            return pd.Series(dtype="Int64", index=df_stock_base.index, name="secid")

        # Clean and convert data types
        mapping["date_start"] = pd.to_datetime(mapping["date_start"])
        mapping["date_end"] = pd.to_datetime(mapping["date_end"])
        mapping["score"] = pd.to_numeric(mapping["score"], errors="coerce").fillna(0)
        mapping["date_end"] = mapping["date_end"].fillna(pd.Timestamp.max)
        mapping["permno"] = mapping["permno"].astype("int64")
        mapping["secid"] = mapping["secid"].astype("int64")

        # Initialize result series
        result_series = pd.Series(
            dtype="Int64", index=df_stock_base.index, name="secid"
        )

        # Process by PERMNO for efficiency
        for permno in base["permno"].unique():
            # Get relevant data
            base_permno = base[base["permno"] == permno]
            mapping_permno = mapping[mapping["permno"] == permno]

            if mapping_permno.empty:
                continue

            # Clean mapping data for this PERMNO
            mapping_permno = mapping_permno.dropna(subset=["date_start"])
            mapping_permno = mapping_permno.sort_values(
                ["date_start", "score"], ascending=[True, False]
            )
            mapping_permno = mapping_permno.drop_duplicates(
                ["date_start"], keep="first"
            )
            mapping_permno = mapping_permno.sort_values(
                ["score", "date_start"], ascending=[False, True]
            )

            # Map each stock record
            for _, stock_row in base_permno.iterrows():
                stock_date = stock_row["date"]
                row_id = stock_row["_row_id"]

                # Find valid mappings for this date
                valid_mappings = mapping_permno[
                    (mapping_permno["date_start"] <= stock_date)
                    & (mapping_permno["date_end"] >= stock_date)
                ]

                if not valid_mappings.empty:
                    # Use the best mapping (highest score)
                    best_mapping = valid_mappings.iloc[0]
                    result_series.loc[row_id] = best_mapping["secid"]

        return result_series

    def _map_permno_to_gvkey_single_threaded(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_gvkey: pd.DataFrame,
        verbose: bool,
    ) -> pd.Series:
        """
        Robust PERMNO to GVKEY mapping that handles all edge cases.
        """
        # Validate inputs
        if df_stock_base.empty:
            return pd.Series(dtype="object", index=df_stock_base.index, name="gvkey")

        # Prepare base data
        base = df_stock_base[["permno", "date"]].copy()
        base["permno"] = base["permno"].astype("int64")
        base["date"] = pd.to_datetime(base["date"])
        base["_row_id"] = base.index

        # Prepare mapping data with validation
        mapping = df_permno_gvkey.copy()

        # Remove invalid records
        mapping = mapping.dropna(subset=["permno", "gvkey"])

        if len(mapping) == 0:
            print("    No valid GVKEY mapping records")
            return pd.Series(dtype="object", index=df_stock_base.index, name="gvkey")

        # Clean and convert data types
        mapping["permno"] = mapping["permno"].astype("int64")
        mapping["gvkey"] = mapping["gvkey"].astype(str)
        mapping["date_start"] = pd.to_datetime(mapping["date_start"])
        mapping["date_end"] = pd.to_datetime(mapping["date_end"])
        mapping["date_end"] = mapping["date_end"].fillna(pd.Timestamp.max)

        # Create ranking for link quality
        prim_rank = {"P": 0, "C": 1}
        type_rank = {"LC": 0, "LU": 1}
        mapping["_rank_prim"] = mapping["linkprim"].map(prim_rank).fillna(9)
        mapping["_rank_type"] = mapping["linktype"].map(type_rank).fillna(9)

        # Initialize result series
        result_series = pd.Series(
            dtype="object", index=df_stock_base.index, name="gvkey"
        )

        # Process by PERMNO for efficiency
        for permno in base["permno"].unique():
            # Get relevant data
            base_permno = base[base["permno"] == permno]
            mapping_permno = mapping[mapping["permno"] == permno]

            if mapping_permno.empty:
                continue

            # Clean mapping data for this PERMNO
            mapping_permno = mapping_permno.dropna(subset=["date_start"])
            mapping_permno = mapping_permno.sort_values(
                ["date_start", "_rank_prim", "_rank_type"]
            )
            mapping_permno = mapping_permno.drop_duplicates(
                ["date_start"], keep="first"
            )
            mapping_permno = mapping_permno.sort_values(
                ["_rank_prim", "_rank_type", "date_start"]
            )

            # Map each stock record
            for _, stock_row in base_permno.iterrows():
                stock_date = stock_row["date"]
                row_id = stock_row["_row_id"]

                # Find valid mappings for this date
                valid_mappings = mapping_permno[
                    (mapping_permno["date_start"] <= stock_date)
                    & (mapping_permno["date_end"] >= stock_date)
                ]

                if not valid_mappings.empty:
                    # Use the best mapping (best link quality)
                    best_mapping = valid_mappings.iloc[0]
                    result_series.loc[row_id] = best_mapping["gvkey"]

        return result_series

    def add_identifiers_by_year(
        self,
        pipeline,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """
        Load stock data with identifiers year by year for better memory management.

        Args:
            pipeline: The pipeline object containing WRDS loader and cache methods
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
        """
        start_year = pd.to_datetime(start_date).year
        end_year = pd.to_datetime(end_date).year

        all_results = []

        # Load mapping data once (cached for efficiency)
        permno_secid = pipeline._get_permno_secid_mapping_cached()
        permno_gvkey = pipeline._get_permno_gvkey_mapping_cached()

        for year in range(start_year, end_year + 1):
            # Calculate year boundaries
            if year == start_year and year == end_year:
                year_start, year_end = start_date, end_date
            elif year == start_year:
                year_start, year_end = start_date, f"{year}-12-31"
            elif year == end_year:
                year_start, year_end = f"{year}-01-01", end_date
            else:
                year_start, year_end = f"{year}-01-01", f"{year}-12-31"

            # Load and process stock data for this year
            stock_data = pipeline.wrds_loader.load_stock_base_data_optimized(
                year_start, year_end
            )

            if not stock_data.empty:
                result = self.add_identifiers(
                    stock_data,
                    df_permno_secid=permno_secid,
                    df_permno_gvkey=permno_gvkey,
                    verbose=False,
                )

                all_results.append(result)
            else:
                print(f"Year {year}: No data found")

        # Combine all years
        if all_results:
            final_result = pd.concat(all_results, ignore_index=True)

            return final_result
        else:
            print("No data processed for any year")
            return pd.DataFrame()
