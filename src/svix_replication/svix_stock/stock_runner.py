import pandas as pd
import gc

from ..config import ReplicationConfig
from ..data_handling import DataPaths, CacheManager
from .stock_data_handling.stock_data_pipeline import StockDataPipeline
from .stock_data_handling.stock_wrds import WRDSStockLoader
from .stock_vector_svix import VectorizedStockSVIX
from .stock_average_variance import AverageStockVarianceCalculator


class MultiYearStockProcessor:
    def __init__(
        self,
        config: ReplicationConfig,
        cache_manager: CacheManager,
        wrds_loader: WRDSStockLoader,
        use_cache: bool = False,
    ):
        self.config = config
        self.cache_manager = cache_manager
        self.wrds_loader = wrds_loader
        self.use_cache = use_cache

    def process_years(self, start_year: int, end_year: int) -> None:
        """Process multiple years and save results."""
        for year in range(start_year, end_year + 1):
            print(f"Processing {year}...")
            print("-" * 80)

            try:
                self._process_single_year(year)
                self._cleanup_year_cache(year)
                gc.collect()
                print(f"Processing {year} completed")

            except Exception as e:
                print(f"Failed: {str(e)[:50]}")
                gc.collect()

    def _process_single_year(self, year: int) -> None:
        """Process single year and save both individual and variance results."""
        start_date = f"{year}-01-01"
        end_date = f"{year}-12-31"

        # Check if already processed
        if self._year_already_processed(year):
            print(f"{year} already calculated")
            return

        # Run pipeline
        paths = DataPaths(start_date=start_date, end_date=end_date)
        pipeline = StockDataPipeline(
            config=self.config,
            paths=paths,
            wrds_loader=self.wrds_loader,
            cache_manager=self.cache_manager,
            use_cache=self.use_cache,
        )

        merged_data, _, _ = pipeline.run(start_date, end_date)

        # Calculate SVIX
        vectorizer = VectorizedStockSVIX(merged_data, self.config)
        individual_results = vectorizer.calculate_all_svix_chunked()
        individual_results["year"] = year

        # Calculate variance indices
        calculator = AverageStockVarianceCalculator()
        filtered_results = calculator.apply_data_quality_filters(
            individual_results, filter_type="lenient"
        )
        variance_indices = calculator.calculate_variance_indices(filtered_results)
        variance_indices["year"] = year

        # Save results
        self.cache_manager.set(individual_results, f"individual_results_{year}")
        self.cache_manager.set(variance_indices, f"variance_indices_{year}")

        self._cleanup_year_cache(year)

        del merged_data, individual_results, variance_indices

    def _year_already_processed(self, year: int) -> bool:
        """Check if year already processed."""
        return self.cache_manager.exists(
            f"individual_results_{year}"
        ) and self.cache_manager.exists(f"variance_indices_{year}")

    def _cleanup_year_cache(self, year: int) -> None:
        """Clean up intermediate cache files for a year."""
        patterns = [
            f"volatility_surface_{year}",
            f"merged_processed_data_{year}",
            f"stock_pipeline_complete_{year}",
            f"sp500_with_identifiers_{year}",
            f"stock_additional_data_{year}",
            f"compustat_shares_price_{year}",
            f"compustat_monthly_data_{year}",
        ]
        for pattern in patterns:
            self.cache_manager.clear(pattern)

    def combine_all_results(
        self, start_year: int, end_year: int, result_type: str = "both"
    ) -> None:
        """Combine all individual and variance indices results

        Args:
            start_year (str): Define start year of final file.
            end_year (str): Define end year of final file
            result_type (str, optional): Define kind of file that should be combined. Can be "individual", "variance" or "both".
        """
        if result_type in ["individual", "both"]:
            self._combine_results(
                "individual_results",
                f"final_individual_results_{start_year}_{end_year}",
            )

        if result_type in ["variance", "both"]:
            self._combine_results(
                "variance_indices", f"final_variance_indices_{start_year}_{end_year}"
            )

    def _combine_results(self, cache_prefix: str, final_name: str) -> None:
        """Combine results with given prefix into final result."""
        yearly_caches = sorted(
            [
                cache
                for cache in self.cache_manager.list_caches()
                if cache.startswith(cache_prefix)
            ]
        )

        if not yearly_caches:
            print(f"No {cache_prefix} files found")
            return

        print(f"Combining {len(yearly_caches)} {cache_prefix} files:")

        # Start with first year
        first_data = self.cache_manager.get(yearly_caches[0])
        self.cache_manager.set(first_data, final_name)

        # Append remaining years one by one
        for cache_name in yearly_caches[1:]:
            year_data = self.cache_manager.get(cache_name)
            self.cache_manager.append(year_data, final_name)

        print(f"Final {final_name} saved")

    # Convert existing pickle files to parquet (Helper functions to handle individual file sizes, which are extremely big and block memory)
    def convert_to_parquet():
        for year in range(1996, 2024):
            try:
                df = pd.read_pickle(f"data/cache/individual_results_{year}.pkl")
                df.to_parquet(f"data/cache/individual_results_{year}.parquet")
                print(f"Converted {year}")
            except Exception as e:
                print(f"Failed {year}: {e}")

    # Then combine parquet files (much faster)
    def combine_parquet_files():
        dfs = []
        for year in range(1996, 2024):
            df = pd.read_parquet(f"data/cache/individual_results_{year}.parquet")
            dfs.append(df)

        combined = pd.concat(dfs, ignore_index=True)
        combined.to_parquet("data/cache/final_individual_results_1996_2023.parquet")
        return combined
