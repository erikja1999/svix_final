from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parents[2]))

import pandas as pd
from svix_replication.data_handling import DataProcessor
from svix_replication.config import ReplicationConfig
from svix_replication.thesis_results.data_cleaning_table import (
    OptionCleaningDiagnostics,
)


def generate_cleaning_tables():
    """Generate LaTeX tables for data cleaning steps across different time periods."""

    # Load the cached raw data
    print("Loading data...")
    df = pd.read_pickle("data/cache/raw_options_total.pkl")
    df_opt, df_underlying, df_yield = df

    # Debug: Check data structure
    print(f"Original options data shape: {df_opt.shape}")
    print(f"Underlying data shape: {df_underlying.shape}")
    print(f"Options date range: {df_opt['date'].min()} to {df_opt['date'].max()}")
    print(
        f"Underlying date range: {df_underlying.index.min()} to {df_underlying.index.max()}"
    )

    # Convert date column to datetime if needed
    if not pd.api.types.is_datetime64_any_dtype(df_opt["date"]):
        df_opt["date"] = pd.to_datetime(df_opt["date"])

    # Filter for Martin period (1996-2012)
    df_martin = df_opt[df_opt["date"] <= pd.to_datetime("2012-01-31")].copy()
    print(f"Martin period data shape: {df_martin.shape}")
    print(f"Martin date range: {df_martin['date'].min()} to {df_martin['date'].max()}")

    # Filter for extended period (1996-2023)
    df_extended = df_opt[df_opt["date"] > pd.to_datetime("2012-01-31")].copy()
    print(f"Extended period data shape: {df_extended.shape}")
    print(
        f"Extended date range: {df_extended['date'].min()} to {df_extended['date'].max()}"
    )

    # Check underlying data index type
    print(f"Underlying index type: {type(df_underlying.index)}")
    print(f"Underlying index sample: {df_underlying.index[:5]}")

    # Initialize config and processor
    config = ReplicationConfig.default()
    processor = DataProcessor(config)

    # Test merge with smaller dataset first
    print("\nTesting merge with Martin data...")
    try:
        df_martin_merged = processor._merge_underlying_prices_into_options(
            df_martin, df_underlying
        )
        print(f"Martin merged successfully: {df_martin_merged.shape}")
    except Exception as e:
        print(f"Martin merge failed: {e}")
        return

    print("\nTesting merge with extended data...")
    try:
        df_extended_merged = processor._merge_underlying_prices_into_options(
            df_extended, df_underlying
        )
        print(f"Extended merged successfully: {df_extended_merged.shape}")
    except Exception as e:
        print(f"Extended merge failed: {e}")
        return

    # If we get here, continue with the cleaning...
    print("\nProceeding with cleaning...")

    # Create diagnostics instances
    diagnostics_martin_svix = OptionCleaningDiagnostics("1996-2012")
    diagnostics_extended_svix = OptionCleaningDiagnostics("1996-2023")

    # Only run cleaning if merges were successful
    if len(df_martin_merged) > 0:
        print("Processing Martin period cleaning...")
        df_martin_adjusted = processor.adjust.adjust_option_timestamp(df_martin_merged)
        processor.cleaner._clean_option_data(
            df_martin_adjusted, max_days=550, diagnostics=diagnostics_martin_svix
        )

        print("\nMartin cleaning results:")
        print(diagnostics_martin_svix.to_latex())

    if len(df_extended_merged) > 0:
        print("Processing extended period cleaning...")
        df_extended_adjusted = processor.adjust.adjust_option_timestamp(
            df_extended_merged
        )
        processor.cleaner._clean_option_data(
            df_extended_adjusted, max_days=550, diagnostics=diagnostics_extended_svix
        )

        print("\nExtended cleaning results:")
        print(diagnostics_extended_svix.to_latex())


if __name__ == "__main__":
    generate_cleaning_tables()
