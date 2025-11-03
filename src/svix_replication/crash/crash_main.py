import logging
from pathlib import Path
from datetime import datetime
import pandas as pd

from svix_replication.config import ReplicationConfig
from svix_replication.data_handling import DataPaths, DataPipeline
from svix_replication.utils import Timer, SkipLogger
from svix_replication.crash.crash_pipeline import CrashPipeline
from svix_replication.crash.crash_runner import CrashRunner
from svix_replication.data_handling import WRDSLoader

# Configuration
CACHE = True
DELTA = 0.8
START_DATE = "1996-01-04"
END_DATE = "1999-12-31"


def crash_main():
    """Lightweight version for crash probability calculations only."""
    # Minimal setup
    config = ReplicationConfig.default()
    timing = Timer(config)
    paths = DataPaths(start_date=START_DATE, end_date=END_DATE)

    wrds_loader = WRDSLoader(config)

    # Data import
    with timing.timer("data_loading"):
        data_pipeline = DataPipeline(
            config, paths, wrds_loader, use_processed_cache=CACHE
        )
        if not CACHE:
            data_pipeline.clear_cache()
        df_svix = data_pipeline.run()[0]

    # Get unique dates
    unique_dates = sorted(pd.to_datetime(df_svix["date"].unique()))

    # Initialize crash pipeline
    crash_runner = CrashRunner(
        config=config, paths=paths, df_svix=df_svix, dates=unique_dates, delta=DELTA
    )

    # Core calculation
    with timing.timer("crash_calculation"):
        crash_results = crash_runner.run_all()

    # Save results
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    crash_results.to_csv(Path("data/results") / f"{stamp}_crash.csv", index=False)

    # Minimal logging
    logging.info(f"Crash calculation took {timing.registry['crash_calculation']:.2f}s")


if __name__ == "__main__":
    crash_main()
