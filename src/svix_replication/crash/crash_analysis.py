import pandas as pd
import numpy as np


def load_data():
    """Load crash probability results and paper benchmarks"""
    # Load our results
    own_results = pd.read_csv("data/results/20250914_203734_new_crash.csv")
    own_results["date"] = pd.to_datetime(own_results["date"])
    own_results["year_month"] = own_results["date"].dt.to_period("M")
    own_results["term"] = own_results["term"].astype(str)

    # Load Martin et al. benchmark
    colnames = ["date", "30", "60", "90", "180", "360"]
    martin = pd.read_csv(
        "data/source/crash_martin.csv",
        sep=";",
        decimal=",",
        header=None,
        names=colnames,
        encoding="utf-8-sig",
    )

    # Convert dates and reshape
    martin["date"] = martin["date"].apply(
        lambda x: pd.to_datetime(
            f"{int(x.split('-')[0])}-{int(x.split('-')[1]):02d}-01"
        )
    )
    for col in colnames[1:]:
        martin[col] = pd.to_numeric(martin[col], errors="coerce")
    martin["year_month"] = martin["date"].dt.to_period("M")

    paper_results = martin.melt(
        id_vars=["year_month"],
        value_vars=["30", "60", "90", "180", "360"],
        var_name="term",
        value_name="crash_martin",
    )
    paper_results["term"] = paper_results["term"].astype(str)

    return own_results, paper_results


def identify_adjustments(df):
    """Flag extrapolation and interpolation periods"""
    df = df.copy()

    # Near month flags
    df["extrapolated_near"] = df["delta_strike_near"] < df["put_min_strike_near"]
    df["interpolated_near"] = df["delta_strike_near"] > df["put_min_strike_near"]

    # Next month flags
    df["extrapolated_next"] = df["delta_strike_next"] < df["put_min_strike_next"]
    df["interpolated_next"] = df["delta_strike_next"] > df["put_min_strike_next"]

    # Combined flags
    df["extrapolated"] = df["extrapolated_near"] | df["extrapolated_next"]
    df["interpolated"] = df["interpolated_near"] | df["interpolated_next"]

    return df


def calculate_monthly_stats(df):
    """Aggregate daily data to monthly with adjustment ratios"""
    monthly_stats = (
        df.groupby(["year_month", "term"])
        .agg(
            {
                "crash_prob_term": ["mean", "std", "count"],
                "extrapolated": ["sum", "count"],
                "interpolated": ["sum", "count"],
                "extrapolated_near": ["sum", "count"],
                "interpolated_near": ["sum", "count"],
                "extrapolated_next": ["sum", "count"],
                "interpolated_next": ["sum", "count"],
            }
        )
        .reset_index()
    )

    # Flatten columns
    monthly_stats.columns = [
        "year_month",
        "term",
        "crash_prob_monthly_mean",
        "crash_prob_monthly_std",
        "n_days",
        "n_extrapolated_days",
        "n_total_days_extrap",
        "n_interpolated_days",
        "n_total_days_interp",
        "n_extrapolated_near_days",
        "n_total_days_extrap_near",
        "n_interpolated_near_days",
        "n_total_days_interp_near",
        "n_extrapolated_next_days",
        "n_total_days_extrap_next",
        "n_interpolated_next_days",
        "n_total_days_interp_next",
    ]

    # Calculate ratios
    monthly_stats["extrapolation_ratio"] = (
        monthly_stats["n_extrapolated_days"] / monthly_stats["n_total_days_extrap"]
    )
    monthly_stats["interpolation_ratio"] = (
        monthly_stats["n_interpolated_days"] / monthly_stats["n_total_days_interp"]
    )
    monthly_stats["extrapolation_ratio_near"] = (
        monthly_stats["n_extrapolated_near_days"]
        / monthly_stats["n_total_days_extrap_near"]
    )
    monthly_stats["interpolation_ratio_near"] = (
        monthly_stats["n_interpolated_near_days"]
        / monthly_stats["n_total_days_interp_near"]
    )
    monthly_stats["extrapolation_ratio_next"] = (
        monthly_stats["n_extrapolated_next_days"]
        / monthly_stats["n_total_days_extrap_next"]
    )
    monthly_stats["interpolation_ratio_next"] = (
        monthly_stats["n_interpolated_next_days"]
        / monthly_stats["n_total_days_interp_next"]
    )

    return monthly_stats


def merge_and_calculate_differences(monthly_stats, paper_results):
    """Merge with benchmark and calculate differences"""
    merged = pd.merge(
        monthly_stats, paper_results, on=["year_month", "term"], how="inner"
    )

    merged["crash_diff_pp"] = (
        merged["crash_prob_monthly_mean"] - merged["crash_martin"]
    ) * 100
    merged["crash_diff_pct"] = (
        (merged["crash_prob_monthly_mean"] - merged["crash_martin"])
        / merged["crash_martin"]
    ) * 100
    merged["crash_diff_abs"] = np.abs(merged["crash_diff_pp"])

    return merged


def calculate_correlations(merged_data):
    """Calculate correlations between adjustment ratios and differences"""
    correlations = {}
    terms = sorted(merged_data["term"].unique(), key=lambda x: int(x))

    for term in terms:
        term_data = merged_data[merged_data["term"] == term]
        if len(term_data) > 10:
            correlations[term] = {
                "extrap_corr_abs": term_data["extrapolation_ratio"].corr(
                    term_data["crash_diff_abs"]
                ),
                "extrap_corr_pp": term_data["extrapolation_ratio"].corr(
                    term_data["crash_diff_pp"]
                ),
                "interp_corr_abs": term_data["interpolation_ratio"].corr(
                    term_data["crash_diff_abs"]
                ),
                "interp_corr_pp": term_data["interpolation_ratio"].corr(
                    term_data["crash_diff_pp"]
                ),
                "n_observations": len(term_data),
            }
    return correlations


def analyze_extrapolation_impact(merged_data):
    """Bin by extrapolation ratio and analyze impact"""
    merged_data["extrap_bin"] = pd.cut(
        merged_data["extrapolation_ratio"],
        bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
        include_lowest=True,
    )

    summary = (
        merged_data.groupby("extrap_bin", observed=False)
        .agg(
            {
                "crash_diff_abs": ["mean", "median", "std"],
                "crash_diff_pp": ["mean", "median"],
                "extrapolation_ratio": ["mean", "count"],
            }
        )
        .round(3)
    )

    return merged_data, summary


def print_correlation_summary(correlations):
    """Print correlation results"""
    print("Correlation Summary:")
    print("Term    | Extrap-Abs | Extrap-PP | Interp-Abs | Interp-PP |  N   ")
    print("-" * 70)

    for term in sorted(correlations.keys(), key=lambda x: int(x)):
        c = correlations[term]
        extrap_abs = (
            f"{c['extrap_corr_abs']:9.3f}"
            if not pd.isna(c["extrap_corr_abs"])
            else "      nan"
        )
        extrap_pp = (
            f"{c['extrap_corr_pp']:8.3f}"
            if not pd.isna(c["extrap_corr_pp"])
            else "     nan"
        )
        interp_abs = (
            f"{c['interp_corr_abs']:9.3f}"
            if not pd.isna(c["interp_corr_abs"])
            else "      nan"
        )
        interp_pp = (
            f"{c['interp_corr_pp']:8.3f}"
            if not pd.isna(c["interp_corr_pp"])
            else "     nan"
        )

        print(
            f"{term:7} | {extrap_abs} | {extrap_pp} | {interp_abs} | {interp_pp} | {c['n_observations']:4d}"
        )


def main():
    """Run crash probability analysis"""
    print("Loading data...")
    own_results, paper_results = load_data()
    print(f"Own: {len(own_results):,} rows, Paper: {len(paper_results):,} rows")

    print("Identifying adjustments...")
    own_results = identify_adjustments(own_results)
    extrap_pct = own_results["extrapolated"].mean() * 100
    interp_pct = own_results["interpolated"].mean() * 100
    print(f"Extrapolated: {extrap_pct:.1f}%, Interpolated: {interp_pct:.1f}%")

    print("Calculating monthly statistics...")
    monthly_stats = calculate_monthly_stats(own_results)

    print("Merging with benchmarks...")
    merged_data = merge_and_calculate_differences(monthly_stats, paper_results)
    print(f"Merged: {len(merged_data):,} observations")
    print(f"Mean absolute difference: {merged_data['crash_diff_abs'].mean():.3f} pp")

    print("Calculating correlations...")
    correlations = calculate_correlations(merged_data)
    print_correlation_summary(correlations)

    print("Analyzing extrapolation impact...")
    merged_data, extrap_summary = analyze_extrapolation_impact(merged_data)
    print("\nExtrapolation Impact:")
    print(extrap_summary)

    print("\nAnalysis complete.")
    return merged_data, correlations, extrap_summary


if __name__ == "__main__":
    results = main()
