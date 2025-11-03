from pathlib import Path
import pandas as pd
import numpy as np
from typing import Tuple, List

# File paths
RESULT_CSV_V1 = Path("data/results/20250725_113609_new.csv")
RESULT_CSV_V2 = Path("data/results/20250809_123559_zero_strike_delta_total.csv")
MARTIN_DATA_PATH = Path("data/source/martin_results_all.csv")

# Analysis parameters
REPLICATION_WINDOW = ("1996-01-04", "2012-01-31")
EXTENSION_WINDOW = ("2013-01-01", "2023-08-31")
QUANTILES = [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]


def load_and_filter_data(
    path: Path, window: Tuple[str, str], value_col: str = "lower_bound"
) -> pd.DataFrame:
    """Load CSV data and filter by date window."""
    df = pd.read_csv(path, parse_dates=["date"])

    # Scale to percentage if values are in decimals
    if value_col in df.columns and df[value_col].max() < 1:
        df[value_col] = df[value_col] * 100

    # Filter by window
    filtered_df = df[(df.date >= window[0]) & (df.date <= window[1])]
    print(
        f"Loaded {len(filtered_df)} observations from {filtered_df.date.min()} to {filtered_df.date.max()}"
    )
    return filtered_df


def get_martin_published_results() -> pd.DataFrame:
    """Return Martin's published results."""
    terms = [30, 60, 90, 180, 360]
    return pd.DataFrame(
        {
            "term": terms,
            "Mean": [5.00, 5.00, 4.96, 4.89, 4.64],
            "Std": [4.60, 3.99, 3.60, 2.97, 2.43],
            "Skew": [4.03, 3.37, 3.01, 2.37, 1.87],
            "Kurt": [24.6, 17.5, 14.0, 9.13, 5.99],
            "Min": [0.83, 1.01, 1.07, 1.30, 1.47],
            "1\\%": [1.03, 1.20, 1.29, 1.53, 1.64],
            "10\\%": [1.54, 1.65, 1.75, 1.95, 2.07],
            "25\\%": [2.44, 2.61, 2.69, 2.88, 2.81],
            "50\\%": [3.91, 4.11, 4.24, 4.39, 4.35],
            "75\\%": [5.74, 5.91, 5.95, 6.00, 5.72],
            "90\\%": [8.98, 8.54, 8.17, 7.69, 7.19],
            "99\\%": [25.7, 23.5, 21.4, 16.9, 13.9],
            "Max": [55.0, 46.1, 39.1, 29.0, 21.5],
        }
    )


def calculate_summary_stats(
    df: pd.DataFrame, value_col: str = "lower_bound"
) -> pd.DataFrame:
    """Calculate summary statistics by term."""
    grp = df.groupby("term")[value_col]

    # Basic statistics
    stats = grp.agg(["mean", "std", "min", "max"])
    stats.columns = ["Mean", "Std", "Min", "Max"]

    # Add skew and kurtosis
    stats["Skew"] = grp.apply(lambda x: x.skew())
    stats["Kurt"] = grp.apply(lambda x: x.kurtosis())

    # Add quantiles
    qs = grp.quantile(QUANTILES).unstack()
    qs.columns = [f"{int(q*100)}\\%" for q in QUANTILES]

    # Combine in desired order
    result = pd.concat(
        [stats[["Mean", "Std", "Skew", "Kurt", "Min"]], qs, stats[["Max"]]], axis=1
    ).reset_index()
    return result


def calculate_delta_analysis_stats(df: pd.DataFrame) -> dict:
    """Calculate delta statistics by term and find top 10 highest values."""
    metrics = {
        "zero_strike_delta": ["zero_strike_delta_near", "zero_strike_delta_next"],
        "delta_mean": ["delta_mean_near", "delta_mean_next"],
        "delta_std": ["delta_std_near", "delta_std_next"],
    }

    results = {}

    for metric_name, columns in metrics.items():
        missing_cols = [col for col in columns if col not in df.columns]
        if missing_cols:
            print(f"Missing columns for {metric_name}: {missing_cols}")
            results[metric_name] = {"stats": pd.DataFrame(), "top10": pd.DataFrame()}
            continue

        metric_results = {}
        top_10_combined = []

        for col in columns:
            suffix = col.split("_")[-1]  # 'near' or 'next'

            # Summary stats by term
            grp = df.groupby("term")[col]
            summary_stats = pd.DataFrame(
                {
                    "term": grp.mean().index,
                    "mean": grp.mean().values,
                    "std": grp.std().values,
                    "max": grp.max().values,
                    "min": grp.min().values,
                    "contract": suffix,
                }
            )
            metric_results[suffix] = summary_stats

            # Top 10 for this contract type
            top_10_temp = df.nlargest(10, col)[["date", "term", col]].copy()
            top_10_temp["contract"] = suffix
            top_10_temp.rename(columns={col: metric_name}, inplace=True)
            top_10_combined.append(top_10_temp)

        # Combine results
        combined_stats = pd.concat(
            [metric_results["near"], metric_results["next"]], ignore_index=True
        )
        combined_top10 = pd.concat(top_10_combined, ignore_index=True).nlargest(
            10, metric_name
        )

        results[metric_name] = {"stats": combined_stats, "top10": combined_top10}

    return results


def analyze_differences_by_time_periods(
    df: pd.DataFrame, martin_published: pd.DataFrame, term: int = 30
) -> dict:
    """Analyze how differences from Martin vary across time periods."""
    term_data = df[df["term"] == term].copy()
    martin_mean = martin_published[martin_published["term"] == term]["Mean"].iloc[0]

    # Calculate differences
    term_data["diff_from_martin"] = term_data["lower_bound"] - martin_mean
    term_data["abs_diff_from_martin"] = abs(term_data["diff_from_martin"])
    term_data["year"] = term_data["date"].dt.year

    # Define periods
    term_data["period"] = pd.cut(
        term_data["year"],
        bins=[1995, 1999, 2003, 2007, 2012],
        labels=["1996-1999", "2000-2003", "2004-2007", "2008-2012"],
        include_lowest=True,
    )

    # Calculate statistics by period
    period_stats = (
        term_data.groupby("period")
        .agg(
            {
                "diff_from_martin": ["mean", "std", "min", "max"],
                "abs_diff_from_martin": ["mean", "std", "min", "max"],
                "lower_bound": ["mean", "std", "count"],
                "zero_strike_delta_near": ["mean", "std"],
                "zero_strike_delta_next": ["mean", "std"],
                "delta_mean_near": ["mean", "std"],
                "delta_mean_next": ["mean", "std"],
                "delta_std_near": ["mean", "std"],
                "delta_std_next": ["mean", "std"],
            }
        )
        .round(6)
    )

    # Flatten column names
    period_stats.columns = ["_".join(col).strip() for col in period_stats.columns]

    # Calculate yearly statistics
    yearly_stats = (
        term_data.groupby("year")
        .agg(
            {
                "diff_from_martin": "mean",
                "abs_diff_from_martin": "mean",
                "lower_bound": "mean",
                "zero_strike_delta_near": "mean",
                "zero_strike_delta_next": "mean",
                "delta_mean_near": "mean",
                "delta_mean_next": "mean",
            }
        )
        .round(6)
    )

    return {
        "term_data": term_data,
        "period_stats": period_stats,
        "yearly_stats": yearly_stats,
        "martin_mean": martin_mean,
    }


def analyze_high_vs_low_difference_periods(
    df: pd.DataFrame,
    martin_published: pd.DataFrame,
    term: int = 30,
    percentile_cutoff: float = 0.5,
) -> dict:
    """Analyze delta statistics during high vs low difference periods."""
    term_data = df[df["term"] == term].copy()

    if term_data.empty:
        print(f"No data found for {term}-day term")
        return {}

    # Get Martin's published mean
    martin_mean = martin_published[martin_published["term"] == term]["Mean"].iloc[0]

    # Calculate absolute difference
    term_data["abs_diff_from_martin"] = abs(term_data["lower_bound"] - martin_mean)

    # Determine cutoff
    cutoff_value = term_data["abs_diff_from_martin"].quantile(1 - percentile_cutoff)

    # Classify periods
    high_diff_data = term_data[term_data["abs_diff_from_martin"] >= cutoff_value]
    low_diff_data = term_data[term_data["abs_diff_from_martin"] < cutoff_value]

    print(f"\nAnalyzing {term}-day term:")
    print(f"Martin mean: {martin_mean:.2f}%, Cutoff: {cutoff_value:.2f}")
    print(
        f"High diff: {len(high_diff_data)}, Low diff: {len(low_diff_data)} observations"
    )

    # Define delta columns
    delta_columns = [
        "zero_strike_delta_near",
        "zero_strike_delta_next",
        "delta_mean_near",
        "delta_mean_next",
        "delta_std_near",
        "delta_std_next",
    ]

    results = {
        "term": term,
        "martin_mean": martin_mean,
        "cutoff_value": cutoff_value,
        "high_diff_stats": {},
        "low_diff_stats": {},
        "comparison": {},
        "high_diff_data": high_diff_data,
        "low_diff_data": low_diff_data,
    }

    # Calculate statistics for each delta column
    for col in delta_columns:
        if col not in term_data.columns:
            continue

        high_stats = {
            "mean": high_diff_data[col].mean(),
            "std": high_diff_data[col].std(),
            "median": high_diff_data[col].median(),
            "min": high_diff_data[col].min(),
            "max": high_diff_data[col].max(),
            "count": len(high_diff_data),
        }

        low_stats = {
            "mean": low_diff_data[col].mean(),
            "std": low_diff_data[col].std(),
            "median": low_diff_data[col].median(),
            "min": low_diff_data[col].min(),
            "max": low_diff_data[col].max(),
            "count": len(low_diff_data),
        }

        comparison = {
            "mean_diff": high_stats["mean"] - low_stats["mean"],
            "mean_diff_pct": (
                ((high_stats["mean"] - low_stats["mean"]) / low_stats["mean"] * 100)
                if low_stats["mean"] != 0
                else np.nan
            ),
            "std_diff": high_stats["std"] - low_stats["std"],
            "median_diff": high_stats["median"] - low_stats["median"],
        }

        results["high_diff_stats"][col] = high_stats
        results["low_diff_stats"][col] = low_stats
        results["comparison"][col] = comparison

    return results


def calculate_comparison_metrics(
    df1: pd.DataFrame, df2: pd.DataFrame, suffix1: str, suffix2: str
) -> pd.DataFrame:
    """Calculate differences between two summary DataFrames."""
    metrics = (
        ["Mean", "Std", "Skew", "Kurt", "Min"]
        + [f"{int(q*100)}\\%" for q in QUANTILES]
        + ["Max"]
    )

    # Merge DataFrames
    comp = pd.merge(df1, df2, on="term", suffixes=(f"_{suffix1}", f"_{suffix2}"))

    # Calculate differences and percentage differences
    for metric in metrics:
        col1 = f"{metric}_{suffix1}"
        col2 = f"{metric}_{suffix2}"
        comp[f"{metric}_diff"] = comp[col2] - comp[col1]
        comp[f"{metric}_diff_pct"] = 100 * comp[f"{metric}_diff"] / comp[col1]

    # Total absolute percentage difference
    diff_pct_cols = [f"{metric}_diff_pct" for metric in metrics]
    comp["Total_diff_pct"] = comp[diff_pct_cols].abs().sum(axis=1)

    return comp


def run_all_comparisons(
    martin_pub: pd.DataFrame,
    mine_v1: pd.DataFrame,
    mine_v2: pd.DataFrame,
    martin_recalc: pd.DataFrame,
) -> dict:
    """Run all comparisons and return results."""
    return {
        "v1_vs_martin": calculate_comparison_metrics(
            martin_pub, mine_v1, "martin_pub", "mine_v1"
        ),
        "v2_vs_martin": calculate_comparison_metrics(
            martin_pub, mine_v2, "martin_pub", "mine_v2"
        ),
        "method_vs_martin": calculate_comparison_metrics(
            martin_pub, martin_recalc, "martin_pub", "martin_recalc"
        ),
        "v1_vs_v2": calculate_comparison_metrics(
            mine_v1, mine_v2, "mine_v1", "mine_v2"
        ),
    }


def print_comparison_summary(comparisons: dict) -> None:
    """Print summary of comparison results."""
    print("=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    totals = {}
    labels = {
        "v1_vs_martin": "Replication v1 vs Martin Published",
        "v2_vs_martin": "Replication v2 vs Martin Published",
        "method_vs_martin": "Method on Martin Data vs Martin Published",
        "v1_vs_v2": "Replication v1 vs v2",
    }

    for comp_name, comp_df in comparisons.items():
        total = comp_df["Total_diff_pct"].sum()
        totals[comp_name] = total
        print(f"{labels[comp_name]}: {total:.2f}%")

    best_replication = "v1" if totals["v1_vs_martin"] < totals["v2_vs_martin"] else "v2"
    print(f"\nBest performing replication: {best_replication}")


def print_time_period_analysis(analysis_results: dict) -> None:
    """Print time period analysis results."""
    period_stats = analysis_results["period_stats"]
    yearly_stats = analysis_results["yearly_stats"]
    martin_mean = analysis_results["martin_mean"]

    print(f"\nTIME PERIOD ANALYSIS - 30-DAY TERM")
    print(f"Martin mean: {martin_mean:.2f}%")

    print(f"\nPeriod Analysis:")
    print(f"Period        Your Mean   Diff      Abs Diff  Count")
    print(f"-" * 55)

    for period in period_stats.index:
        your_mean = period_stats.loc[period, "lower_bound_mean"]
        diff_mean = period_stats.loc[period, "diff_from_martin_mean"]
        abs_diff = period_stats.loc[period, "abs_diff_from_martin_mean"]
        count = period_stats.loc[period, "lower_bound_count"]
        print(
            f"{period:<12} {your_mean:<10.2f} {diff_mean:<8.2f} {abs_diff:<8.2f} {count:<8.0f}"
        )

    print(f"\nTop Years by Absolute Difference:")
    yearly_sorted = yearly_stats.sort_values("abs_diff_from_martin", ascending=False)
    for year in yearly_sorted.head(5).index:
        your_mean = yearly_sorted.loc[year, "lower_bound"]
        diff = yearly_sorted.loc[year, "diff_from_martin"]
        abs_diff = yearly_sorted.loc[year, "abs_diff_from_martin"]
        print(f"{year}: {your_mean:.2f}% (diff: {diff:+.2f}, abs: {abs_diff:.2f})")


def print_high_low_analysis(analysis_results: dict) -> None:
    """Print high vs low difference analysis."""
    if not analysis_results:
        return

    term = analysis_results["term"]
    print(f"\nHIGH VS LOW DIFFERENCE ANALYSIS - {term}-DAY TERM")
    print(f"Martin mean: {analysis_results['martin_mean']:.2f}%")
    print(f"Cutoff: {analysis_results['cutoff_value']:.2f}")

    delta_columns = list(analysis_results["high_diff_stats"].keys())

    print(
        f"\nMetric                   High Mean      Low Mean       Difference     % Change"
    )
    print(f"-" * 80)

    for col in delta_columns:
        high_mean = analysis_results["high_diff_stats"][col]["mean"]
        low_mean = analysis_results["low_diff_stats"][col]["mean"]
        diff = analysis_results["comparison"][col]["mean_diff"]
        pct_change = analysis_results["comparison"][col]["mean_diff_pct"]
        print(
            f"{col:<25} {high_mean:<14.6f} {low_mean:<14.6f} {diff:<14.6f} {pct_change:<10.2f}%"
        )


def print_delta_analysis(delta_analysis: dict, period_name: str) -> None:
    """Print delta analysis results."""
    print(f"\nDELTA ANALYSIS - {period_name.upper()}")
    print(f"-" * 60)

    for metric_name in ["zero_strike_delta", "delta_mean", "delta_std"]:
        if not delta_analysis[metric_name]["stats"].empty:
            print(f"\n{metric_name.replace('_', ' ').title()} Summary:")
            print(
                delta_analysis[metric_name]["stats"].to_string(
                    index=False, float_format="%.6f"
                )
            )

            print(f"\nTop 10 {metric_name.replace('_', ' ').title()} Values:")
            print(
                delta_analysis[metric_name]["top10"].to_string(
                    index=False, float_format="%.6f"
                )
            )


def main():
    """Main analysis function."""
    print("Martin (2017) Replication Comparison Analysis")
    print("=" * 80)

    # Load datasets
    print("Loading datasets...")
    df_mine_v1 = load_and_filter_data(RESULT_CSV_V1, REPLICATION_WINDOW)
    df_mine_v2 = load_and_filter_data(RESULT_CSV_V2, REPLICATION_WINDOW)
    df_mine_v2_ext = load_and_filter_data(RESULT_CSV_V2, EXTENSION_WINDOW)
    df_martin_data = load_and_filter_data(MARTIN_DATA_PATH, REPLICATION_WINDOW)

    # Get Martin's published results
    martin_published = get_martin_published_results()

    # Calculate summary statistics
    print("\nCalculating summary statistics...")
    mine_v1_stats = calculate_summary_stats(df_mine_v1)
    mine_v2_stats = calculate_summary_stats(df_mine_v2)
    martin_recalc_stats = calculate_summary_stats(df_martin_data)

    # Run comparisons
    print("Running comparisons...")
    comparisons = run_all_comparisons(
        martin_published, mine_v1_stats, mine_v2_stats, martin_recalc_stats
    )
    print_comparison_summary(comparisons)

    # Delta analysis
    print("\nDelta Analysis:")
    delta_analysis_repl = calculate_delta_analysis_stats(df_mine_v2)
    delta_analysis_ext = calculate_delta_analysis_stats(df_mine_v2_ext)

    print_delta_analysis(delta_analysis_repl, "Replication")
    print_delta_analysis(delta_analysis_ext, "Extension")

    # High vs low difference analysis
    high_low_analysis = analyze_high_vs_low_difference_periods(
        df_mine_v2, martin_published, term=30, percentile_cutoff=0.5
    )
    print_high_low_analysis(high_low_analysis)

    # Time period analysis
    time_analysis = analyze_differences_by_time_periods(
        df_mine_v2, martin_published, term=30
    )
    print_time_period_analysis(time_analysis)

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
