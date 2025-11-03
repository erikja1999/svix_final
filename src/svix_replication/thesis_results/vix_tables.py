from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp


def load_vix_data(cboe_path: Path, own_path: Path, term_days: int = 30) -> pd.DataFrame:
    """
    Load CBOE VIX and own VIX replication data, merge them.

    Args:
        cboe_path: Path to CBOE VIX CSV file
        own_path: Path to own VIX replication CSV file
        term_days: Term in days for own VIX data (default 30)

    Returns:
        DataFrame with columns: DATE, cboe_vix, own_vix, difference
    """
    # Load CBOE VIX data
    df_cboe = pd.read_csv(cboe_path, parse_dates=["DATE"])
    df_cboe = df_cboe[["DATE", "CLOSE"]].rename(columns={"CLOSE": "cboe_vix"})

    # Load own VIX replication data
    df_own = pd.read_csv(own_path, parse_dates=["date"])
    df_own = df_own[df_own["term"] == term_days][["date", "vix"]].copy()
    df_own = df_own.rename(columns={"date": "DATE", "vix": "own_vix"})

    # Merge datasets
    merged = pd.merge(df_cboe, df_own, on="DATE", how="inner")
    merged["difference"] = merged["own_vix"] - merged["cboe_vix"]

    return merged


def split_by_period(
    df: pd.DataFrame, break_date: str = "2012-01-31"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split VIX data into replication and extension periods.

    Args:
        df: Merged VIX DataFrame with DATE column
        break_date: Date to split periods (default "2012-01-31")

    Returns:
        Tuple of (replication_period_df, extension_period_df)
    """
    break_date = pd.to_datetime(break_date)

    replication_data = df[df["DATE"] <= break_date].copy()
    extension_data = df[df["DATE"] > break_date].copy()

    return replication_data, extension_data


def calculate_vix_statistics_with_ks(
    series: pd.Series,
    reference_series: pd.Series = None,
    quantiles: list = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99],
) -> dict:
    """
    Calculate summary statistics for a VIX series including KS test if reference provided.

    Args:
        series: Pandas Series with VIX data
        reference_series: Reference series for KS test (optional)
        quantiles: List of quantiles to calculate

    Returns:
        Dictionary with statistics including KS test results if reference provided
    """
    stats = {
        "Mean": series.mean(),
        "Std": series.std(),
        "Skew": series.skew(),
        "Kurt": series.kurtosis(),
        "Min": series.min(),
        "Max": series.max(),
    }

    # Add quantiles with percentage labels
    for q in quantiles:
        stats[f"{int(q*100)}\\%"] = series.quantile(q)

    # Add KS test results if reference series is provided
    if reference_series is not None:
        # Clean both series (remove NaN values)
        clean_series = series.dropna()
        clean_reference = reference_series.dropna()

        if len(clean_series) > 0 and len(clean_reference) > 0:
            ks_stat, ks_p = ks_2samp(clean_reference, clean_series)
            stats["KS Stat"] = ks_stat
            stats["KS p-value"] = ks_p
            stats["KS Signif"] = "Yes" if ks_p < 0.05 else "No"
        else:
            stats["KS Stat"] = np.nan
            stats["KS p-value"] = np.nan
            stats["KS Signif"] = "N/A"

    return stats


def create_vix_summary_tables_with_ks(
    replication_data: pd.DataFrame,
    extension_data: pd.DataFrame,
    quantiles: list = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create summary tables for replication and extension periods including KS tests.

    Args:
        replication_data: DataFrame for replication period
        extension_data: DataFrame for extension period
        quantiles: List of quantiles to calculate

    Returns:
        Tuple of (replication_table, extension_table)
    """
    # Define column order to match Martin tables + KS test columns
    base_metrics = (
        ["Mean", "Std", "Skew", "Kurt", "Min"]
        + [f"{int(q*100)}\\%" for q in quantiles]
        + ["Max"]
    )
    ks_metrics = ["KS Stat", "KS p-value", "KS Signif"]
    all_metrics = base_metrics + ks_metrics

    # Create replication period table
    replication_stats = {
        "CBOE VIX": calculate_vix_statistics_with_ks(
            replication_data["cboe_vix"],
            reference_series=None,  # No KS test for CBOE (it's the reference)
            quantiles=quantiles,
        ),
        "Your VIX": calculate_vix_statistics_with_ks(
            replication_data["own_vix"],
            reference_series=replication_data["cboe_vix"],  # KS test vs CBOE
            quantiles=quantiles,
        ),
        "Difference": calculate_vix_statistics_with_ks(
            replication_data["difference"],
            reference_series=None,  # No meaningful KS test for differences
            quantiles=quantiles,
        ),
    }

    # Add empty KS columns for CBOE VIX and Difference
    for metric in ks_metrics:
        replication_stats["CBOE VIX"][metric] = "—"
        replication_stats["Difference"][metric] = "—"

    replication_table = pd.DataFrame(replication_stats).T
    # Reorder columns to put KS tests at the end
    available_metrics = [m for m in all_metrics if m in replication_table.columns]
    replication_table = replication_table[available_metrics]
    replication_table.reset_index(inplace=True)
    replication_table.rename(columns={"index": "1 mo"}, inplace=True)

    # Create extension period table
    extension_stats = {
        "CBOE VIX": calculate_vix_statistics_with_ks(
            extension_data["cboe_vix"],
            reference_series=None,  # No KS test for CBOE
            quantiles=quantiles,
        ),
        "Your VIX": calculate_vix_statistics_with_ks(
            extension_data["own_vix"],
            reference_series=extension_data["cboe_vix"],  # KS test vs CBOE
            quantiles=quantiles,
        ),
        "Difference": calculate_vix_statistics_with_ks(
            extension_data["difference"],
            reference_series=None,  # No meaningful KS test for differences
            quantiles=quantiles,
        ),
    }

    # Add empty KS columns for CBOE VIX and Difference
    for metric in ks_metrics:
        extension_stats["CBOE VIX"][metric] = "—"
        extension_stats["Difference"][metric] = "—"

    extension_table = pd.DataFrame(extension_stats).T
    # Reorder columns to put KS tests at the end
    available_metrics = [m for m in all_metrics if m in extension_table.columns]
    extension_table = extension_table[available_metrics]
    extension_table.reset_index(inplace=True)
    extension_table.rename(columns={"index": "1 mo"}, inplace=True)

    return replication_table, extension_table


def print_vix_latex_tables_with_ks(
    replication_table: pd.DataFrame, extension_table: pd.DataFrame
):
    """
    Print LaTeX-ready output for VIX comparison tables including KS test results.

    Args:
        replication_table: Summary table for replication period
        extension_table: Summary table for extension period
    """

    def print_latex_table(title: str, df: pd.DataFrame):
        print(f"% {title}")
        # Print header
        header_cols = list(df.columns)
        print(" & ".join(header_cols) + " \\\\")

        # Print data rows
        for _, row in df.iterrows():
            vals = [str(row[header_cols[0]])]  # First column (1 mo labels)

            # Format numeric columns
            for col in header_cols[1:]:
                val = row[col]
                if col in ["KS Stat", "KS p-value"]:
                    # Special formatting for KS test results
                    if pd.isna(val) or val == "—":
                        vals.append("—")
                    elif isinstance(val, (int, float)):
                        vals.append(f"{val:.4f}")
                    else:
                        vals.append(str(val))
                elif col == "KS Signif":
                    # KS significance as text
                    vals.append(str(val))
                elif isinstance(val, (int, float)) and not pd.isna(val):
                    # Regular numeric formatting
                    vals.append(f"{val:.2f}")
                else:
                    # Non-numeric or missing values
                    vals.append(str(val))

            print(" & ".join(vals) + " \\\\")
        print()

    print("\n" + "=" * 100)
    print("VIX COMPARISON LATEX OUTPUT WITH KOLMOGOROV-SMIRNOV TESTS")
    print("=" * 100)

    print_latex_table(
        "VIX Comparison: Replication Period (1996-2012)", replication_table
    )
    print_latex_table("VIX Comparison: Extension Period (2013-2024)", extension_table)


def print_ks_test_summary(
    replication_table: pd.DataFrame, extension_table: pd.DataFrame
):
    """Print a summary of KS test results."""

    print("\n" + "=" * 80)
    print("KOLMOGOROV-SMIRNOV TEST SUMMARY")
    print("=" * 80)

    # Extract KS results for Your VIX vs CBOE VIX
    repl_ks_stat = replication_table[replication_table["1 mo"] == "Your VIX"][
        "KS Stat"
    ].iloc[0]
    repl_ks_p = replication_table[replication_table["1 mo"] == "Your VIX"][
        "KS p-value"
    ].iloc[0]
    repl_ks_sig = replication_table[replication_table["1 mo"] == "Your VIX"][
        "KS Signif"
    ].iloc[0]

    ext_ks_stat = extension_table[extension_table["1 mo"] == "Your VIX"][
        "KS Stat"
    ].iloc[0]
    ext_ks_p = extension_table[extension_table["1 mo"] == "Your VIX"][
        "KS p-value"
    ].iloc[0]
    ext_ks_sig = extension_table[extension_table["1 mo"] == "Your VIX"][
        "KS Signif"
    ].iloc[0]

    print("Replication Period (1996-2012):")
    print(f"  KS Statistic: {repl_ks_stat:.4f}")
    print(f"  p-value: {repl_ks_p:.4f}")
    print(f"  Significant at 5%: {repl_ks_sig}")

    print(f"\nExtension Period (2013-2024):")
    print(f"  KS Statistic: {ext_ks_stat:.4f}")
    print(f"  p-value: {ext_ks_p:.4f}")
    print(f"  Significant at 5%: {ext_ks_sig}")

    print(f"\nInterpretation:")
    if repl_ks_sig == "Yes":
        print(
            "- Replication period: Distributions are significantly different (reject null hypothesis)"
        )
    else:
        print(
            "- Replication period: Distributions are not significantly different (fail to reject null hypothesis)"
        )

    if ext_ks_sig == "Yes":
        print(
            "- Extension period: Distributions are significantly different (reject null hypothesis)"
        )
    else:
        print(
            "- Extension period: Distributions are not significantly different (fail to reject null hypothesis)"
        )


# Main execution
if __name__ == "__main__":
    # Configuration - matching your existing paths
    cboe_path = Path("data/source/cboe_vix.csv")
    own_path = Path("data/results/20250802_162645_new_debug_full_time.csv")
    quantiles = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]

    # Load and process VIX data
    print("Loading VIX data...")
    merged_vix_data = load_vix_data(cboe_path, own_path, term_days=30)

    # Split into periods
    print("Splitting into replication and extension periods...")
    replication_data, extension_data = split_by_period(
        merged_vix_data, break_date="2012-01-31"
    )

    # Create summary tables with KS tests
    print("Creating summary tables with KS tests...")
    replication_table, extension_table = create_vix_summary_tables_with_ks(
        replication_data, extension_data, quantiles
    )

    # Print LaTeX output
    print_vix_latex_tables_with_ks(replication_table, extension_table)

    # Print KS test summary
    print_ks_test_summary(replication_table, extension_table)

    # Print summary info
    print("\n" + "=" * 80)
    print("DATA SUMMARY")
    print("=" * 80)
    print(
        f"Replication period: {replication_data['DATE'].min()} to {replication_data['DATE'].max()}"
    )
    print(f"Replication data points: {len(replication_data)}")
    print(
        f"Extension period: {extension_data['DATE'].min()} to {extension_data['DATE'].max()}"
    )
    print(f"Extension data points: {len(extension_data)}")
    print(f"Total data points: {len(merged_vix_data)}")
