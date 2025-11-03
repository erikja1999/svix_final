"""
SVIX Replication
Loads option and yield data, computes VIX/SVIX for each date and term,
and writes out a CSV with results.
"""

import logging
from pathlib import Path
from datetime import datetime
import pandas as pd
from svix_replication import (
    ReplicationConfig,
    DataPaths,
    DataPipeline,
    CacheManager,
    SingleTermPipeline,
    PipelineRunner,
    SkipLogger,
    Timer,
    WRDSLoader,
)

# --- Configuration ---

# Dates
START_DATE = "2010-01-01"
END_DATE = "2010-06-30"

# Use term horizons needed for Stock option calculation?
EXTEND_TERMS = False

# Max expiry days filter
#   Set on 550 to replicate Martin (2017), set on a very high number to not
#   exclude any. This way, the 730 term can also be computed jIscy8-bazqyw-redzys
MAX_DAYS = 100000

# Naming parameters
SUFFIX = "with_two_year_term_2010"

# Processing Parameters:
OUTPUT_MODE = "debug"  # or  "minimal"
CONSEC_ZERO_BID_FILTERING = True

# Cache settings:
CACHE_PROCESSED = True
CACHE_RAW = True
CACHE_DIR = "data/cache"


# --- Main Function ---
def main():
    # Setup of classes for basic configuration, data import and cleaning
    config = ReplicationConfig.default()
    timing = Timer(config)
    skip_logger = SkipLogger()
    paths = DataPaths(start_date=START_DATE, end_date=END_DATE)

    wrds_loader = WRDSLoader(config)

    # Initialize cache manager
    cache_manager = CacheManager(cache_dir=CACHE_DIR)

    # Initialize data pipeline
    data_pipeline = DataPipeline(
        config=config,
        paths=paths,
        wrds_loader=wrds_loader,
        cache_manager=cache_manager,
        use_processed_cache=CACHE_PROCESSED,
        use_raw_cache=CACHE_RAW,
        max_days=MAX_DAYS,
    )

    # Optional: Display cache status for debugging
    cache_status = data_pipeline.cache_status()
    print(f"Cache status: {cache_status}")

    # Data import
    with timing.timer("data_loading"):
        # Clear cache if neither cache type is enabled
        if not CACHE_PROCESSED and not CACHE_RAW:
            data_pipeline.clear_cache()

        df_svix, df_forward, df_yield = data_pipeline.run()

    # Calculation of indices starting with classes configuration
    single_term = SingleTermPipeline(
        config=config,
        paths=paths,
        df_forward=df_forward,
        df_svix=df_svix,
        df_yield_curve=df_yield,
        output_mode=OUTPUT_MODE,
        consec_zero_bid_filtering=CONSEC_ZERO_BID_FILTERING,
    )

    # All unique valuation dates (normalized to day)
    unique_dates = pd.DatetimeIndex(df_svix["date"]).normalize().unique().sort_values()

    # Optional truncation via START_DATE / END_DATE; if empty/None, skip
    def _ts(x):
        return None if x in (None, "") else pd.Timestamp(x)

    start = _ts(START_DATE)
    end = _ts(END_DATE)

    if start is not None or end is not None:
        if start is None:
            start = unique_dates.min()
        if end is None:
            end = unique_dates.max()
        unique_dates = unique_dates[(unique_dates >= start) & (unique_dates <= end)]

    # As list of pandas Timestamps
    unique_dates = list(unique_dates)

    # Initializing the class for calculating the indices
    runner = PipelineRunner(
        config=config,
        single_term_pipeline=single_term,
        dates=unique_dates,
        terms_stock=EXTEND_TERMS,
    )

    # Core calculations
    with timing.timer("full_run"):
        results = runner.run_all()

    # Getting summary informations
    summary = skip_logger.summary()
    print("Skip events:", summary["counts_by_reason"])

    # Create DataFrame with results
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("data/results")
    out_dir.mkdir(exist_ok=True, parents=True)
    result_filename = out_dir / f"{stamp}_{SUFFIX}.csv"
    results.to_csv(result_filename, index=False)

    # Display final cache status
    final_cache_status = data_pipeline.cache_status()
    print(f"Final cache status: {final_cache_status}")

    # End overall timer
    elapsed = timing.registry.get("full_run", 0.0)
    logging.info(f"Full run took {elapsed:.2f}s")

    # Timing summary per step
    logging.info("Timing summary per step:")

    # Print timing
    timing.pretty_print(minimum=0.0)


if __name__ == "__main__":
    # Cache management utilities - uncomment as needed:

    # To see all cache files:
    # cache_manager = CacheManager(cache_dir=CACHE_DIR)
    # print("Available caches:", cache_manager.list_caches())

    # To get detailed cache info:
    # cache_info = cache_manager.get_cache_info()
    # print(f"Cache info: {cache_info}")

    # To clear all caches:
    # cache_manager.clear_all_caches()

    main()
