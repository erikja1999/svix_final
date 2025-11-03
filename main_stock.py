"""
Stock SVIX Calculation Pipeline
Loads stock and options data from WRDS, computes individual stock SVIX,
and calculates variance indices.
"""

from svix_replication import (
    ReplicationConfig,
    CacheManager,
)
from svix_replication.svix_stock import (
    WRDSStockLoader,
    MultiYearStockProcessor,
)

# --- Configuration ---
START_DATE = "2008-01-01"
END_DATE = "2008-12-31"
WRDS_USERNAME = None  # Set your WRDS username or None for prompt

# Cache settings
CACHE_DIR = "data/cache"
USE_CACHE = True
USE_CACHE_INDIVIDUAL = True


# --- Main function ---
def main():
    config = ReplicationConfig.default()
    cache_manager = CacheManager(cache_dir=CACHE_DIR)
    wrds_loader = WRDSStockLoader(config, wrds_username=WRDS_USERNAME)

    processor = MultiYearStockProcessor(
        config=config,
        cache_manager=cache_manager,
        wrds_loader=wrds_loader,
        use_cache=USE_CACHE_INDIVIDUAL,
    )

    start_year = int(START_DATE[:4])
    end_year = int(END_DATE[:4])

    # Process all years
    print("\nProcess all years")
    print("=" * 80)
    processor.process_years(start_year, end_year)

    # Combine results
    print("\nCombining all results")
    processor.combine_all_results(start_year=start_year, end_year=end_year)


if __name__ == "__main__":
    main()
