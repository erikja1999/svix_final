from typing import Optional, Tuple
import pandas as pd

from ...config import ReplicationConfig
from ...data_handling import DataPaths, TimestampAdjuster, CacheManager
from .stock_cleaner import StockCleaner
from .stock_wrds import WRDSStockLoader
from .stock_loader import StockSVIXLoader
from .stock_processor import StockDataProcessor
from .stock_index_mapper import StockIndexMapper


class StockDataPipeline:
    """Hybrid pipeline with caching: WRDS for stock/volatility data, CSV for index SVIX and yield curves."""

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths,
        wrds_loader: Optional[WRDSStockLoader],
        cache_manager: Optional[CacheManager] = None,
        use_cache: bool = True,
    ):
        self.config = config
        self.paths = paths

        # WRDS connection for live data
        self.wrds_loader = wrds_loader

        # Processing components
        self.processor = StockDataProcessor(config, paths)
        self.loader = StockSVIXLoader(config, paths)
        self.mapper = StockIndexMapper()
        self.cleaner = StockCleaner(config)

        # Caching setup
        self.cache_manager = cache_manager or CacheManager()
        self.use_cache = use_cache

    def run(self, start_date="2010-01-01", end_date="2010-12-31"):
        """Complete pipeline with year-specific caching."""
        year = start_date[:4]

        # Use year-specific cache keys
        print("\nComplete?", end=" → ")
        if self.use_cache:
            cache_key = f"stock_pipeline_complete_{year}"
            cached_result = self.cache_manager.get(cache_key)
            if cached_result is not None:
                return cached_result
        print("Cache not available")

        # Step 1: Load S&P 500 stock data with identifiers
        print("\nStock", end=" → ")
        stock_with_ids = self._load_sp500_with_identifiers_cached(start_date, end_date)

        # Step 2: Add additional information
        print("\nAdditional", end=" → ")
        stock_with_ids_and_additional = self._load_and_merge_additional_data_cached(
            start_date, end_date, stock_with_ids
        )

        # Step 3: Load volatility surface
        print("\nVolatility", end=" → ")
        volatility_data = self._load_volatility_for_stocks_cached(
            stock_with_ids_and_additional, start_date, end_date
        )

        # Step 5: Merge and process volatility with stock data
        print("\nMerging and processing", end=" → ")
        merged_data = self._merge_and_process_cached(
            volatility_data, stock_with_ids_and_additional, start_date, end_date
        )

        # Cache complete result
        result = (
            merged_data,
            volatility_data,
            stock_with_ids_and_additional,
        )
        # Cache with year-specific key
        if self.use_cache:
            self.cache_manager.set(result, f"stock_pipeline_complete_{year}")
        return result

    def _load_sp500_with_identifiers_cached(self, start_date, end_date):
        year = start_date[:4]
        cache_key = f"sp500_with_identifiers_{year}"

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data

        # Choose processing method based on date range
        if self._should_use_yearly_processing(start_date, end_date):
            print("Needs to be calculated")
            result = self.mapper.add_identifiers_by_year(self, start_date, end_date)
        else:
            print("Needs to be calculated")
            # Load base stock data
            stock_data = self.wrds_loader.load_stock_base_data_optimized(
                start_date, end_date
            )

            # Load mapping data (these are relatively static, cache separately)
            print("Loading identifiers")
            permno_secid = self._get_permno_secid_mapping_cached()
            permno_gvkey = self._get_permno_gvkey_mapping_cached()

            # Add identifiers
            result = self.mapper.add_identifiers(
                stock_data, df_permno_secid=permno_secid, df_permno_gvkey=permno_gvkey
            )

        if self.use_cache:
            self.cache_manager.set(result, cache_key)

        return result

    def _get_permno_secid_mapping_cached(self):
        """Get PERMNO-SECID mapping with caching (this data changes infrequently)."""
        cache_key = "permno_secid_mapping"

        print(" PERMNO-SECID mapping", end=" → ")

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data

        result = self.wrds_loader.load_permno_secid_mapping()

        if self.use_cache:
            self.cache_manager.set(result, cache_key)

        return result

    def _get_permno_gvkey_mapping_cached(self):
        """Get PERMNO-GVKEY mapping with caching (this data changes infrequently)."""
        cache_key = "permno_gvkey_mapping"

        print(" PERMNO-GVKEY mapping", end=" → ")

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data

        result = self.wrds_loader.load_permno_gvkey_mapping()

        if self.use_cache:
            self.cache_manager.set(result, cache_key)

        return result

    def _load_and_merge_additional_data_cached(
        self, start_date, end_date, stock_with_ids
    ):
        """Load and merge additional data with caching."""
        year = start_date[:4]
        cache_key = f"stock_additional_data_{year}"

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data

        print("Needs to be calculated.")
        # Load additional data
        total_market_cap = self.wrds_loader.load_sp500_market(start_date, end_date)
        sp500_constituents = self.wrds_loader.load_sp500_constituents(
            start_date, end_date
        )
        compustat_data = self._load_compustat_data_cached(
            stock_with_ids, start_date, end_date
        )
        monthly_compustat_data = self._load_monthly_compustat_data_cached(
            stock_with_ids, start_date, end_date
        )

        # Merge with stock data
        result = self.processor.merge_additional_info(
            stock_with_ids=stock_with_ids,
            total_market_cap=total_market_cap,
            book_to_market=None,
            sp500_constiuent=sp500_constituents,
            compustat_data=compustat_data,
            compustat_data_monthly=monthly_compustat_data,
        )

        if self.use_cache:
            self.cache_manager.set(result, cache_key)

        return result

    def _load_compustat_data_cached(self, stock_with_ids, start_date, end_date):
        """Load Compustat shares outstanding and price data with caching."""
        year = start_date[:4]
        cache_key = f"compustat_shares_price_{year}"

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data

        gvkeys = stock_with_ids["gvkey"].dropna().astype(str).unique().tolist()
        result = self.wrds_loader.load_shrout_and_price_compustat(
            gvkeys, start_date, end_date
        )

        if self.use_cache:
            self.cache_manager.set(result, cache_key)

        return result

    def _load_monthly_compustat_data_cached(self, stock_with_ids, start_date, end_date):
        """Load monthly Compustat data with caching."""
        year = start_date[:4]
        cache_key = f"compustat_monthly_data_{year}"

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                print("Monthly Compustat data loaded from cache")
                return cached_data

        gvkeys = stock_with_ids["gvkey"].dropna().astype(str).unique().tolist()
        result = self.wrds_loader.load_monthly_shrout_and_price_compustat(
            gvkeys, start_date, end_date
        )

        if self.use_cache:
            self.cache_manager.set(
                result, cache_key, start_date=start_date, end_date=end_date
            )

        return result

    def _load_volatility_for_stocks_cached(self, stock_with_ids, start_date, end_date):
        """Load volatility surface with caching."""
        year = start_date[:4]
        cache_key = f"volatility_surface_{year}"

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data

        result = self.processor.load_volatility_surface_yearly(
            self.wrds_loader,
            stock_with_ids,
            start_date,
            end_date,
            cache_manager=self.cache_manager,
        )

        # Optimize memory usage
        result = self.processor.optimize_memory_usage(result)

        # Cache result
        if self.use_cache:
            self.cache_manager.set(
                result,
                cache_key,
            )

        return result

    def _merge_and_process_cached(
        self, volatility_data, stock_with_ids, start_date, end_date
    ):
        """Merge and process data with caching."""
        year = start_date[:4]
        cache_key = f"merged_processed_data_{year}"

        if self.use_cache:
            cached_data = self.cache_manager.get(cache_key)
            if cached_data is not None:
                return cached_data
        print("has to be calculated")

        index_svix = self.loader.load_index_svix(start_date, end_date)

        # Use chunked merge instead of regular merge
        merged = self.processor.merge_options_with_stock_base_chunked(
            options=volatility_data,
            base=stock_with_ids,
            index_svix=index_svix,
            chunk_size=500000,
        )

        # Add time to maturity
        merged["time_to_maturity_years"] = merged["term"] / 365

        # Add risk-free rates and calculate forwards
        result = self.processor._process_rates_and_forwards(merged)

        # Cache result
        if self.use_cache:
            self.cache_manager.set(result, cache_key)
        return result

    def _should_use_yearly_processing(self, start_date, end_date):
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        years_span = (end - start).days / 365
        return years_span > 2
