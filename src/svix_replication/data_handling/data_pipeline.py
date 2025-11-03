from typing import Optional, Tuple
from pathlib import Path
import pandas as pd

from ..config import ReplicationConfig
from .loader import DataLoader
from .processor import DataProcessor
from .paths import DataPaths
from .cache import CacheManager


class DataPipeline:
    """Orchestrates data loading and processing with optional caching."""

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths = None,
        wrds_loader=None,
        cache_manager: Optional[CacheManager] = None,
        use_processed_cache: bool = True,
        use_raw_cache: bool = False,
        max_days: int = 550,
    ):
        self.config = config
        self.paths = paths or DataPaths.default()
        self.loader = DataLoader(config, self.paths, wrds_loader=wrds_loader)
        self.processor = DataProcessor(config)

        # Cache configuration
        self.cache_manager = cache_manager or CacheManager()
        self.use_processed_cache = use_processed_cache
        self.use_raw_cache = use_raw_cache

        # Dataset identifier for caching
        self.dataset_name = f"{pd.to_datetime(self.paths.start_date).strftime('%Y%m%d') if self.paths.start_date else 'open'}_{pd.to_datetime(self.paths.end_date).strftime('%Y%m%d') if self.paths.end_date else 'open'}"

        # Variables
        self.max_days = max_days

    def run(
        self, diagnostics_svix=None, diagnostic_forward=None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load and process data with caching."""

        # Try processed cache first
        if self.use_processed_cache:
            processed_data = self.cache_manager.get(f"processed_{self.dataset_name}")
            if processed_data is not None:
                return processed_data

        # Try raw cache
        raw_data = None
        if self.use_raw_cache:
            raw_data = self.cache_manager.get(f"raw_{self.dataset_name}")

        # Load data if not cached
        if raw_data is None:
            raw_data = self._load_raw_data()

            # Cache raw data if enabled
            if self.use_raw_cache:
                self.cache_manager.set(raw_data, f"raw_{self.dataset_name}")

        # Process data
        processed_data = self._process_data(
            raw_data, diagnostics_svix, diagnostic_forward
        )

        # Cache processed data if enabled
        if self.use_processed_cache:
            self.cache_manager.set(processed_data, f"processed_{self.dataset_name}")

        return processed_data

    def _load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load raw data using the loader."""
        return self.loader.load()

    def _process_data(
        self,
        raw_data: Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
        diagnostic_svix=None,
        diagnostic_forward=None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Process raw data using the processor."""
        df_opt, df_under, df_yield = raw_data
        df_svix, df_forward = self.processor.process(
            df_opt,
            df_under,
            df_yield,
            self.max_days,
            diagnostic_svix,
            diagnostic_forward,
        )
        return (df_svix, df_forward, df_yield)

    # Convenience methods that delegate to cache manager
    def clear_cache(self, cache_type: str = "all") -> int:
        """Clear caches for this dataset."""
        return self.cache_manager.clear_dataset_cache(self.dataset_name, cache_type)

    def cache_status(self) -> dict:
        """Get cache status for this dataset."""
        return self.cache_manager.get_dataset_cache_status(self.dataset_name)
