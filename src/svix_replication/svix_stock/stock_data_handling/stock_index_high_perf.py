import pandas as pd
import numpy as np
from typing import Optional, List, Tuple
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from functools import partial
import time


class HighPerformanceStockIndexMapper:
    """High-performance mapper using vectorized operations and multiprocessing."""

    def __init__(self, n_cores: Optional[int] = None):
        """Initialize with specified number of cores (defaults to all available)."""
        self.n_cores = n_cores or mp.cpu_count()
        print(f"    Initialized high-performance mapper with {self.n_cores} cores")

    @staticmethod
    def _process_permno_chunk_secid(args: Tuple) -> pd.DataFrame:
        """Process a chunk of PERMNOs for SECID mapping (for multiprocessing)."""
        permno_chunk, base_data, mapping_data = args

        results = []

        for permno in permno_chunk:
            # Get data for this specific PERMNO only
            base_permno = base_data[base_data["permno"] == permno].copy()
            mapping_permno = mapping_data[mapping_data["permno"] == permno].copy()

            if len(mapping_permno) == 0 or len(base_permno) == 0:
                continue

            # Clean and sort mapping data
            mapping_permno = mapping_permno.dropna(subset=["date_start"])
            mapping_permno = mapping_permno.sort_values(
                ["score", "date_start"], ascending=[False, True]
            )
            mapping_permno = mapping_permno.drop_duplicates(
                ["date_start"], keep="first"
            )

            # Process each stock record individually
            for _, stock_row in base_permno.iterrows():
                stock_date = stock_row["date"]
                row_id = stock_row["_row_id"]

                # Find valid mappings for this specific date
                valid_mappings = mapping_permno[
                    (mapping_permno["date_start"] <= stock_date)
                    & (mapping_permno["date_end"] >= stock_date)
                ]

                if len(valid_mappings) > 0:
                    # Take the best mapping (highest score)
                    best_mapping = valid_mappings.iloc[0]
                    results.append({"_row_id": row_id, "secid": best_mapping["secid"]})

        return pd.DataFrame(results) if results else pd.DataFrame()

    @staticmethod
    def _process_permno_chunk_gvkey(args: Tuple) -> pd.DataFrame:
        """Process a chunk of PERMNOs for GVKEY mapping (for multiprocessing)."""
        permno_chunk, base_data, mapping_data = args

        # Ranking for best match
        prim_rank = {"P": 0, "C": 1}
        type_rank = {"LC": 0, "LU": 1}

        results = []

        for permno in permno_chunk:
            # Get data for this PERMNO
            base_permno = base_data[base_data["permno"] == permno].copy()
            mapping_permno = mapping_data[mapping_data["permno"] == permno].copy()

            if len(mapping_permno) == 0 or len(base_permno) == 0:
                continue

            # Add ranking and clean data
            mapping_permno["_r1"] = mapping_permno["linkprim"].map(prim_rank).fillna(9)
            mapping_permno["_r2"] = mapping_permno["linktype"].map(type_rank).fillna(9)
            mapping_permno = mapping_permno.dropna(subset=["date_start"])
            mapping_permno = mapping_permno.sort_values(["_r1", "_r2", "date_start"])
            mapping_permno = mapping_permno.drop_duplicates(
                ["date_start"], keep="first"
            )

            # Vectorized approach: create all combinations and filter
            base_expanded = base_permno.assign(key=1)
            mapping_expanded = mapping_permno.assign(key=1)

            # Cross join
            cross_joined = pd.merge(
                base_expanded, mapping_expanded, on="key", suffixes=("", "_map")
            )
            cross_joined = cross_joined.drop("key", axis=1)

            # Vectorized date filtering
            valid_mask = (cross_joined["date"] >= cross_joined["date_start"]) & (
                cross_joined["date"] <= cross_joined["date_end"]
            )
            valid_matches = cross_joined[valid_mask].copy()

            if len(valid_matches) > 0:
                # Keep best match per row (best link quality)
                valid_matches = valid_matches.sort_values(
                    ["_row_id", "_r1", "_r2"], ascending=[True, True, True]
                )
                best_matches = valid_matches.drop_duplicates("_row_id", keep="first")
                results.append(best_matches[["_row_id", "gvkey"]])

        return pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    def map_permno_to_secid_parallel(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_secid: pd.DataFrame,
        chunk_size: int = 25,
    ) -> pd.Series:
        """
        High-performance parallel SECID mapping using all CPU cores.
        """
        print("    🔥 SECID Mapping (High-Performance Parallel)")
        print("    " + "=" * 45)

        start_time = time.time()

        # Prepare base data
        base = df_stock_base[["permno", "date"]].copy()
        base["date"] = pd.to_datetime(base["date"])
        base["_row_id"] = base.index
        base["permno"] = base["permno"].astype("int64")

        # Prepare mapping data
        mapping = df_permno_secid.copy()
        print(f"    • Original mapping records: {len(mapping):,}")
        mapping = mapping.dropna(subset=["permno", "secid"])
        print(f"    • Valid mapping records: {len(mapping):,}")

        if len(mapping) == 0:
            return pd.Series(dtype="Int64", index=df_stock_base.index, name="secid")

        mapping["date_start"] = pd.to_datetime(mapping["date_start"])
        mapping["date_end"] = pd.to_datetime(mapping["date_end"])
        mapping["score"] = pd.to_numeric(mapping["score"], errors="coerce").fillna(0)
        mapping["date_end"] = mapping["date_end"].fillna(pd.Timestamp.max)
        mapping["permno"] = mapping["permno"].astype("int64")
        mapping["secid"] = mapping["secid"].astype("int64")

        print(f"    • Processing {len(base):,} stock records")
        print(f"    • Using {self.n_cores} cores with {chunk_size} PERMNOs per chunk")

        # Split PERMNOs into chunks for parallel processing
        unique_permnos = base["permno"].unique()
        permno_chunks = [
            unique_permnos[i : i + chunk_size]
            for i in range(0, len(unique_permnos), chunk_size)
        ]

        print(f"    • Created {len(permno_chunks):,} chunks for processing")

        # Prepare arguments for parallel processing
        chunk_args = []
        for chunk in permno_chunks:
            chunk_base = base[base["permno"].isin(chunk)]
            chunk_mapping = mapping[mapping["permno"].isin(chunk)]
            chunk_args.append((chunk, chunk_base, chunk_mapping))

        # Process chunks in parallel
        all_results = []
        processed_chunks = 0

        with ProcessPoolExecutor(max_workers=self.n_cores) as executor:
            future_to_chunk = {
                executor.submit(self._process_permno_chunk_secid, args): i
                for i, args in enumerate(chunk_args)
            }

            for future in as_completed(future_to_chunk):
                chunk_idx = future_to_chunk[future]
                try:
                    result = future.result()
                    if len(result) > 0:
                        all_results.append(result)
                    processed_chunks += 1

                    if processed_chunks % 10 == 0:
                        elapsed = time.time() - start_time
                        rate = processed_chunks / elapsed * 60
                        print(
                            f"    Processed {processed_chunks}/{len(permno_chunks)} chunks "
                            f"({rate:.1f} chunks/min, {elapsed:.1f}s elapsed)"
                        )

                except Exception as e:
                    print(f"    Error processing chunk {chunk_idx}: {e}")

        # Combine all results
        result_series = pd.Series(
            dtype="Int64", index=df_stock_base.index, name="secid"
        )

        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            combined_results = combined_results.dropna(subset=["secid", "_row_id"])

            if len(combined_results) > 0:
                # Vectorized assignment
                row_ids = combined_results["_row_id"].astype(int)
                secids = combined_results["secid"].astype("Int64")
                result_series.loc[row_ids] = secids

        # Summary statistics
        total_rows = len(df_stock_base)
        mapped_rows = result_series.notna().sum()
        coverage = mapped_rows / total_rows
        elapsed_total = time.time() - start_time

        print(f"\n    ✓ SECID Parallel Mapping Results:")
        print(f"      • Total time: {elapsed_total:.1f} seconds")
        print(f"      • Total rows: {total_rows:,}")
        print(f"      • Successfully mapped: {mapped_rows:,}")
        print(f"      • Coverage: {coverage:.1%}")
        print(f"      • Unique SECIDs: {result_series.nunique():,}")
        print(
            f"      • Processing rate: {total_rows/elapsed_total:,.0f} records/second"
        )

        return result_series

    def map_permno_to_gvkey_parallel(
        self,
        df_stock_base: pd.DataFrame,
        df_permno_gvkey: pd.DataFrame,
        chunk_size: int = 25,
    ) -> pd.Series:
        """
        High-performance parallel GVKEY mapping using all CPU cores.
        """

        print("    🔥 GVKEY Mapping (High-Performance Parallel)")
        print("    " + "=" * 45)

        start_time = time.time()

        if df_stock_base.empty:
            return pd.Series(dtype="object", index=df_stock_base.index, name="gvkey")

        # Prepare base data
        base = df_stock_base[["permno", "date"]].copy()
        base["permno"] = base["permno"].astype("int64")
        base["date"] = pd.to_datetime(base["date"], errors="coerce")
        base["_row_id"] = base.index

        # Prepare mapping data
        mapping = df_permno_gvkey.copy()
        print(f"    • Original mapping records: {len(mapping):,}")

        mapping = mapping.dropna(subset=["permno", "gvkey"])
        print(f"    • Valid mapping records: {len(mapping):,}")

        if len(mapping) == 0:
            return pd.Series(dtype="object", index=df_stock_base.index, name="gvkey")

        mapping["permno"] = mapping["permno"].astype("int64")
        mapping["gvkey"] = mapping["gvkey"].astype(str)
        mapping["date_start"] = pd.to_datetime(mapping["date_start"], errors="coerce")
        mapping["date_end"] = pd.to_datetime(mapping["date_end"], errors="coerce")
        mapping["date_end"] = mapping["date_end"].fillna(pd.Timestamp.max)

        print(f"    • Processing {len(base):,} stock records")
        print(f"    • Using {self.n_cores} cores with {chunk_size} PERMNOs per chunk")

        # Split PERMNOs into chunks
        unique_permnos = base["permno"].unique()
        permno_chunks = [
            unique_permnos[i : i + chunk_size]
            for i in range(0, len(unique_permnos), chunk_size)
        ]

        # Prepare arguments for parallel processing
        chunk_args = []
        for chunk in permno_chunks:
            chunk_base = base[base["permno"].isin(chunk)]
            chunk_mapping = mapping[mapping["permno"].isin(chunk)]
            chunk_args.append((chunk, chunk_base, chunk_mapping))

        # Process chunks in parallel
        all_results = []
        processed_chunks = 0

        with ProcessPoolExecutor(max_workers=self.n_cores) as executor:
            future_to_chunk = {
                executor.submit(self._process_permno_chunk_gvkey, args): i
                for i, args in enumerate(chunk_args)
            }

            for future in as_completed(future_to_chunk):
                chunk_idx = future_to_chunk[future]
                try:
                    result = future.result()
                    if len(result) > 0:
                        all_results.append(result)
                    processed_chunks += 1

                    if processed_chunks % 10 == 0:
                        elapsed = time.time() - start_time
                        rate = processed_chunks / elapsed * 60
                        print(
                            f"    Processed {processed_chunks}/{len(permno_chunks)} chunks "
                            f"({rate:.1f} chunks/min, {elapsed:.1f}s elapsed)"
                        )

                except Exception as e:
                    print(f"    Error processing chunk {chunk_idx}: {e}")

        # Combine results
        result_series = pd.Series(
            dtype="object", index=df_stock_base.index, name="gvkey"
        )

        if all_results:
            combined_results = pd.concat(all_results, ignore_index=True)
            combined_results = combined_results.dropna(subset=["gvkey", "_row_id"])

            if len(combined_results) > 0:
                row_ids = combined_results["_row_id"].astype(int)
                gvkeys = combined_results["gvkey"].astype(str)
                result_series.loc[row_ids] = gvkeys

        # Summary statistics
        total_rows = len(df_stock_base)
        mapped_rows = result_series.notna().sum()
        coverage = mapped_rows / total_rows
        elapsed_total = time.time() - start_time

        print(f"\n    ✓ GVKEY Parallel Mapping Results:")
        print(f"      • Total time: {elapsed_total:.1f} seconds")
        print(f"      • Total rows: {total_rows:,}")
        print(f"      • Successfully mapped: {mapped_rows:,}")
        print(f"      • Coverage: {coverage:.1%}")
        print(f"      • Unique GVKEYs: {result_series.nunique():,}")
        print(
            f"      • Processing rate: {total_rows/elapsed_total:,.0f} records/second"
        )

        return result_series
