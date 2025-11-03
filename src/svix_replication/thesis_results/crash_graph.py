from __future__ import annotations
import os
import math
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np

# Use LaTeX rendering for font consistency
plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Computer Modern Roman"]
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10


# Custom formatter for siunitx-style numbers (periods as thousand separators)
def siunitx_formatter(x, pos):
    """Format numbers according to siunitx style with periods as thousand separators."""
    if x >= 1000:
        return f"{x:,.0f}".replace(",", ".")
    else:
        return f"{x:.0f}"


DEFAULT_CSV_PATH_OWN = "data/results/20250808_140414_new_crash.csv"
DEFAULT_CSV_PATH_MARTIN = "data/source/crash_martin.csv"

# Path configuration - adjust this to wherever your src folder is:
sys.path.insert(0, "/Users/erik/Python/svix_new/src")


def calculate_monthly_stats(own_results):
    """
    Calculate monthly statistics including detailed extrapolation and interpolation ratios
    """
    # Add this after checking for spline data
    has_num_puts = (
        "num_puts_near" in own_results.columns
        and "num_puts_next" in own_results.columns
    )

    own_results["total_puts_per_final_prob"] = (
        own_results["num_puts_near"] + own_results["num_puts_next"]
    )

    # Group by year_month and term
    monthly_stats = (
        own_results.groupby(["year_month", "term"])
        .agg(
            {
                "crash_prob_term": ["mean", "std", "count"],
                "used_extrapolation": ["sum", "count"],
                "near_extrapolation": ["sum", "count"],
                "next_extrapolation": ["sum", "count"],
                "crash_prob_spline_term": ["mean", "std", "count"],
                "num_puts_near": ["mean", "std"],
                "num_puts_next": ["mean", "std"],
            }
        )
        .reset_index()
    )

    # Flatten column names
    monthly_stats.columns = [
        "year_month",
        "term",
        "crash_prob_monthly_mean",
        "crash_prob_monthly_std",
        "days_per_month",
        "extrapolated_total",
        "extrapolated_total_days",
        "extrapolated_near_total",
        "extrapolated_near_total_days",
        "extrapolated_next_total",
        "extrapolated_next_total_days",
        "crash_prob_monthly_spline_mean",
        "crash_prob_monthly_spline_std",
        "days_per_month_spline",
        "avg_num_puts_near",
        "std_num_puts_near",
        "avg_num_puts_next",
        "std_num_puts_next",
    ]

    # Calculate combined ratios
    monthly_stats["extrapolation_ratio"] = (
        monthly_stats["extrapolated_total"] / monthly_stats["extrapolated_total_days"]
    )

    # Calculate detailed ratios for near month
    monthly_stats["extrapolation_ratio_near"] = (
        monthly_stats["extrapolated_near_total"]
        / monthly_stats["extrapolated_near_total_days"]
    )

    # Calculate detailed ratios for next month
    monthly_stats["extrapolation_ratio_next"] = (
        monthly_stats["extrapolated_next_total"]
        / monthly_stats["extrapolated_next_total_days"]
    )

    if has_num_puts:
        monthly_stats["avg_num_puts_per_near_next"] = (
            monthly_stats["avg_num_puts_near"] + monthly_stats["avg_num_puts_next"]
        ) / 2

    return monthly_stats


def load_and_process_crash_data(
    own_data: str = DEFAULT_CSV_PATH_OWN, martin_data: str = DEFAULT_CSV_PATH_MARTIN
):
    """
    Load, merge, and process crash probability data.

    Returns:
        tuple: (daily_data, monthly_data) - Both DataFrames with merged benchmark data
    """

    # Load and prepare own results
    own_daily = load_own_results(own_data)
    own_monthly = calculate_monthly_stats(own_daily)

    # Load and prepare Martin benchmark
    martin_monthly = load_martin_benchmark(martin_data)

    # Merge datasets
    merged_daily = merge_with_martin(own_daily, martin_monthly)
    merged_monthly = merge_with_martin(own_monthly, martin_monthly)

    # Calculate differences and final metrics
    merged_monthly = calculate_differences(merged_monthly)

    # Select the monthly columns you want to add to daily
    monthly_cols_to_merge = [
        "year_month",
        "term",
        "crash_prob_monthly_mean",
        "crash_prob_monthly_std",
        "extrapolation_ratio",
        "extrapolation_ratio_near",
        "extrapolation_ratio_next",
        "avg_num_puts_near",
        "std_num_puts_near",
        "avg_num_puts_next",
        "std_num_puts_next",
        "avg_num_puts_per_near_next",
    ]

    # Filter to only existing columns
    monthly_cols_to_merge = [
        col for col in monthly_cols_to_merge if col in merged_monthly.columns
    ]

    monthly_subset = merged_monthly[monthly_cols_to_merge].copy()

    # Merge monthly data back to daily
    merged_daily = pd.merge(
        merged_daily,
        monthly_subset,
        on=["year_month", "term"],
        how="left",
        suffixes=("", "_monthly"),  # Add suffix to avoid duplicate column names
    )

    # Save processed data
    merged_daily.to_csv("data/results/processed_crash_daily.csv", index=False)
    merged_monthly.to_csv("data/results/processed_crash_monthly.csv", index=False)

    return merged_daily, merged_monthly


def load_own_results(filepath: str):
    """Load and prepare our model's results"""
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    df["year_month"] = df["date"].dt.to_period("M")
    df["term"] = df["term"].astype(int)

    # Add extrapolation flags
    df = add_extrapolation_flags(df)

    # Add smoothed probabilities
    df["crash_prob_smoothed"] = df.groupby("term")["crash_prob_term"].transform(
        lambda x: x.rolling(window=20, min_periods=10).mean()
    )

    df["crash_prob_term"] *= 100
    df["crash_prob_smoothed"] *= 100

    return df


def load_martin_benchmark(filepath: str):
    """Load and process Martin et al. benchmark data"""
    colnames = ["date", "30", "60", "90", "180", "360"]

    martin = pd.read_csv(
        filepath,
        sep=";",
        decimal=",",
        header=None,
        names=colnames,
        encoding="utf-8-sig",
    )

    # Convert date and numeric columns
    martin["date"] = martin["date"].apply(convert_year_month_to_date)
    for col in colnames[1:]:
        martin[col] = pd.to_numeric(martin[col], errors="coerce")

    martin["year_month"] = martin["date"].dt.to_period("M")

    # Reshape from wide to long format
    martin_long = martin.melt(
        id_vars=["year_month"],
        value_vars=["30", "60", "90", "180", "360"],
        var_name="term",
        value_name="crash_martin",
    )
    martin_long["term"] = martin_long["term"].astype(int)
    martin_long["crash_martin"] *= 100

    return martin_long


def merge_with_martin(df, martin_data):
    """Merge our data with Martin benchmark"""
    return pd.merge(df, martin_data, on=["year_month", "term"], how="left")


def calculate_differences(df):
    """Calculate differences to Martin benchmark"""
    # Calculate differences
    df["difference_pp"] = df["crash_prob_monthly_mean"] - df["crash_martin"]
    df["abs_difference_pp"] = np.abs(df["difference_pp"])
    df["difference_pct"] = (df["difference_pp"] / df["crash_martin"]) * 100

    return df


def add_extrapolation_flags(df):
    """Add extrapolation flags to dataset"""
    df["used_extrapolation"] = (df["alpha_strike_near"] < df["put_min_strike_near"]) | (
        df["alpha_strike_next"] < df["put_min_strike_next"]
    )
    df["near_extrapolation"] = df["alpha_strike_near"] < df["put_min_strike_near"]
    df["next_extrapolation"] = df["alpha_strike_next"] < df["put_min_strike_next"]
    return df


def convert_year_month_to_date(ym_str):
    """Helper function to convert year-month string to datetime"""
    year, month = map(int, ym_str.split("-"))
    return pd.to_datetime(f"{year}-{month:02d}-01")


def create_latex_table_replication(merged_monthly, df_daily):
    """
    Create summary table and export to LaTeX using pd.to_latex()
    """

    # Add total puts column to daily data
    df_daily["total_puts"] = df_daily["num_puts_near"] + df_daily["num_puts_next"]

    # Aggregate puts data to monthly
    puts_monthly = (
        df_daily.groupby(["year_month", "term"])
        .agg({"total_puts": "mean"})
        .reset_index()
    )
    puts_monthly.columns = ["year_month", "term", "avg_total_puts"]

    # Merge with monthly data
    merged_monthly = pd.merge(
        merged_monthly, puts_monthly, on=["year_month", "term"], how="left"
    )

    # Add time period flag
    merged_monthly["year"] = merged_monthly["year_month"].dt.to_timestamp().dt.year
    merged_monthly["pre_2004"] = merged_monthly["year"] < 2004

    # Clean data - only observations with benchmark data
    clean_data = merged_monthly.dropna(subset=["crash_martin"]).copy()

    # Calculate statistics by term
    table_data = []

    for term in sorted(clean_data["term"].unique()):
        term_data = clean_data[clean_data["term"] == term]

        # Overall stats
        row = {
            "Term": term,
            "Crash_Prob_Mean": term_data["crash_prob_monthly_mean"].mean(),
            "Crash_Prob_Std": term_data["crash_prob_monthly_mean"].std(),
            "Diff_Martin_Mean": term_data["difference_pp"].mean(),
            "Diff_Martin_Std": term_data["difference_pp"].std(),
            "Near_Extrap": term_data["extrapolation_ratio_near"].mean(),
            "Next_Extrap": term_data["extrapolation_ratio_next"].mean(),
        }

        # Puts data
        row["Avg_Puts"] = term_data["avg_total_puts"].mean()

        # Pre-2004 stats
        pre_2004 = term_data[term_data["pre_2004"]]
        if len(pre_2004) > 0:
            row["Pre_2004_Puts"] = pre_2004["avg_total_puts"].mean()
            row["Pre_2004_Diff"] = pre_2004["abs_difference_pp"].mean()

        # Post-2004 stats
        post_2004 = term_data[~term_data["pre_2004"]]
        if len(post_2004) > 0:
            row["Post_2004_Puts"] = post_2004["avg_total_puts"].mean()
            row["Post_2004_Diff"] = post_2004["abs_difference_pp"].mean()

        table_data.append(row)

    # Create DataFrame and export to LaTeX
    table_df = pd.DataFrame(table_data)
    latex_output = table_df.to_latex(index=False, float_format="%.3f")

    return latex_output


def save_crash_plots_diff(
    df: pd.DataFrame, out_dir: str = "data/graphs", break_date="2012-01-31"
):
    """
    For each unique term in df:
    - Plot lower_bound vs. date with axis break
    - Add difference plot under left panel
    - Save each as .png under out_dir with VIX graph styling
    """
    os.makedirs(out_dir, exist_ok=True)

    # Add this right after the function definition, before the groupby loop:
    df_filtered = df[df["term"].isin([30, 180, 360])].copy()

    for term, sub in df_filtered.groupby("term"):

        sub = sub.sort_values("date")

        # Convert break_date to datetimeax_
        break_date = pd.to_datetime(break_date)

        # Split data into two periods
        replication_data = sub[sub["date"] <= break_date].copy()
        extension_data = sub[sub["date"] > break_date].copy()

        # Calculate time proportions
        replication_days = (
            replication_data["date"].max() - replication_data["date"].min()
        ).days
        extension_days = (
            extension_data["date"].max() - extension_data["date"].min()
        ).days
        total_days = replication_days + extension_days

        # Calculate width ratios
        replication_ratio = replication_days / total_days
        extension_ratio = extension_days / total_days

        # Create figure with 2x2 subplot grid
        fig = plt.figure(figsize=(12, 3))
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[replication_ratio, extension_ratio],
            height_ratios=[6, 1.25],
            hspace=0.175,
            wspace=0.015,
        )

        # Main plots (top row)
        ax1 = fig.add_subplot(gs[0, 0])  # Top left
        ax2 = fig.add_subplot(gs[0, 1])  # Top right

        # Difference plot (bottom left only)
        ax_diff = fig.add_subplot(gs[1, 0])  # Bottom left

        # Plot main data
        ax1.plot(
            replication_data["date"],
            replication_data["crash_prob_smoothed"],
            color="black",
            linewidth=0.4,
            solid_capstyle="round",
            zorder=2,
        )
        ax1.plot(
            replication_data["date"],
            replication_data["crash_martin"],
            color="cornflowerblue",
            linewidth=1.2,
            solid_capstyle="round",
            zorder=1,
        )

        ax2.plot(
            extension_data["date"],
            extension_data["crash_prob_smoothed"],
            color="black",
            linewidth=0.4,
            solid_capstyle="round",
            zorder=2,
        )

        replication_data["difference"] = (
            replication_data["crash_prob_monthly_mean"]
            - replication_data["crash_martin"]
        )

        ax_diff.plot(
            replication_data["date"],
            replication_data["difference"],
            linewidth=0.8,
            color="crimson",
            solid_capstyle="round",
            zorder=2,
        )

        # Set x-axis limits to match ax1
        left_margin = pd.Timedelta(days=100)
        right_margin = pd.Timedelta(days=0)
        left_margin_ax2 = pd.Timedelta(days=0)
        right_margin_ax2 = pd.Timedelta(days=100)

        # Set x-axis limits
        ax1.set_xlim(
            replication_data["date"].min() - left_margin,
            replication_data["date"].max() + right_margin,
        )
        ax2.set_xlim(
            extension_data["date"].min() - left_margin_ax2,
            extension_data["date"].max() + right_margin_ax2,
        )
        ax_diff.set_xlim(
            replication_data["date"].min() - left_margin,
            replication_data["date"].max() + right_margin,
        )

        # Set y-axis limits for main plots
        y_max = (
            20  # max(sub["crash_prob_term"].max(), sub["crash_martin"].max()) * 1.075
        )
        y_min = 0

        # X-axis ticks
        ax1.set_xticks([pd.to_datetime(f"{year}-01-01") for year in range(1996, 2013)])
        ax1.set_xticklabels(
            [
                "",
                "",
                "",
                "",
                "2000",
                "",
                "",
                "",
                "",
                "2005",
                "",
                "",
                "",
                "",
                "2010",
                "",
                "",
            ]
        )

        ax2.set_xticks([pd.to_datetime(f"{year}-01-01") for year in range(2013, 2025)])
        ax2.set_xticklabels(["", "", "2015", "", "", "", "", "2020", "", "", "", ""])

        # X-axis ticks for difference plot (with labels)
        ax_diff.set_xticks(
            [pd.to_datetime(f"{year}-01-01") for year in range(1996, 2013)]
        )
        ax_diff.set_xticklabels([""] * 17)

        # Y-axis ticks for top row (VIX and SVIX)
        upper_major_steps = 5
        upper_minor_steps = 1
        y_major_ticks = [
            i * upper_major_steps
            for i in range(
                math.floor(y_min / upper_major_steps),
                math.ceil(y_max / upper_major_steps) + 1,
            )
        ]
        y_minor_ticks = [
            i * upper_minor_steps
            for i in range(
                math.floor(y_min / upper_minor_steps),
                math.ceil(y_max / upper_minor_steps) + 1,
            )
        ]

        # Left column gets y-labels, right column gets ticks only
        ax1.set_yticks(y_major_ticks)
        ax1.set_yticks(y_minor_ticks, minor=True)
        ax2.set_yticks(y_major_ticks)
        ax2.set_yticks(y_minor_ticks, minor=True)

        ax2.set_yticklabels([])

        ax1.set_ylim(y_min, y_max)
        ax2.set_ylim(y_min, y_max)

        diff_max = (
            max(
                replication_data["difference"].max(),
                replication_data["difference"].max(),
            )
            * 1.2
        )
        actual_min = replication_data["difference"].min()
        # Create margin that's proportional to data but with reasonable bounds
        margin = max(1.5, abs(actual_min) * 0.3)
        diff_min = actual_min - margin

        # Calculate the range of differences
        diff_range = diff_max - diff_min
        target_ticks = 2
        rough_step = diff_range / target_ticks

        # Round to nice numbers
        nice_steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
        major_steps = min(nice_steps, key=lambda x: abs(x - rough_step))
        minor_steps = major_steps / 4  # Minor ticks are 1/5 of major

        # Ticks every 1 unit instead of every 10
        diff_major_ticks = [
            i * major_steps
            for i in range(
                math.floor(diff_min / major_steps),
                math.ceil(diff_max / major_steps) + 1,
            )
        ]
        diff_minor_ticks = [
            i * minor_steps
            for i in range(
                math.floor(diff_min / minor_steps),
                math.ceil(diff_max / minor_steps) + 1,
            )
            if i * minor_steps not in diff_major_ticks
        ]
        ax_diff.set_yticks(diff_major_ticks)
        ax_diff.set_yticks(diff_minor_ticks, minor=True)

        ax_diff.set_ylim(diff_min, diff_max)

        # Add zero reference line
        ax_diff.axhline(0, color="grey", linewidth=0.3, alpha=0.7, zorder=0)

        # Style all axes
        style_axis_ticks(
            ax1,
            ax2,
            ax_diff,
            major_length=3,
            minor_length=2,
            minor_width=0.7,
            major_width=0.8,
        )
        # Add light grey vertical lines at labeled years
        labeled_years_ax1 = [
            pd.to_datetime("2000-01-01"),
            pd.to_datetime("2005-01-01"),
            pd.to_datetime("2010-01-01"),
        ]
        labeled_years_ax2 = [
            pd.to_datetime("2015-01-01"),
            pd.to_datetime("2020-01-01"),
        ]

        for year_date in labeled_years_ax1:
            ax1.axvline(
                year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
            )

        for year_date in labeled_years_ax2:
            ax2.axvline(
                year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
            )

        for year_date in labeled_years_ax1:
            ax_diff.axvline(
                year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
            )

        # Style spines
        for ax in [ax1, ax2, ax_diff]:
            for spine in ax.spines.values():
                spine.set_color("black")
                spine.set_linewidth(0.8)
            ax.grid(False)
            ax.set_xlabel("")
            ax.set_ylabel("")

        # Hide connecting spines
        ax1.spines["right"].set_color("black")
        ax1.spines["right"].set_linewidth(0.6)
        ax2.spines["left"].set_color("black")
        ax2.spines["left"].set_linewidth(0.6)

        # Apply formatting
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))
        ax_diff.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))

        plt.tight_layout()

        # Save with high quality
        fname = Path(out_dir) / f"crash_prob_{int(term)}.png"
        fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"Saved: {fname}")


def save_crash_plots_crisis_comparison(df: pd.DataFrame, out_dir: str = "data/graphs"):
    """
    Plot all terms (30, 180, 360) in one chart comparing:
    - Left panel: Financial crisis period (2006-2010)
    - Right panel: Corona crisis period (2018-2022)
    - Add difference plot under left panel
    - Save as single .png under out_dir with VIX graph styling
    """
    os.makedirs(out_dir, exist_ok=True)

    # Define crisis periods
    financial_crisis_mid = pd.to_datetime("2008-11-01")
    corona_crisis_mid = pd.to_datetime("2020-03-01")

    # Calculate +/- 2 years around midpoints
    financial_crisis_start = financial_crisis_mid - pd.DateOffset(years=2)
    financial_crisis_end = financial_crisis_mid + pd.DateOffset(years=2)
    corona_crisis_start = corona_crisis_mid - pd.DateOffset(years=2)
    corona_crisis_end = corona_crisis_mid + pd.DateOffset(years=2)

    # Filter for target terms
    df_filtered = df[df["term"].isin([30, 180, 360])].copy()

    # Split data into two crisis periods
    financial_data = df_filtered[
        (df_filtered["date"] >= financial_crisis_start)
        & (df_filtered["date"] <= financial_crisis_end)
    ].copy()
    corona_data = df_filtered[
        (df_filtered["date"] >= corona_crisis_start)
        & (df_filtered["date"] <= corona_crisis_end)
    ].copy()

    # Calculate time proportions (both periods are 4 years, so equal)
    financial_days = (financial_data["date"].max() - financial_data["date"].min()).days
    corona_days = (corona_data["date"].max() - corona_data["date"].min()).days
    total_days = financial_days + corona_days

    # Calculate width ratios
    financial_ratio = financial_days / total_days
    corona_ratio = corona_days / total_days

    # Create figure with 2x2 subplot grid
    fig = plt.figure(figsize=(12, 4))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[financial_ratio, corona_ratio],
        wspace=0.05,
    )

    # Main plots (top row)
    ax1 = fig.add_subplot(gs[0, 0])  # Top left - Financial crisis
    ax2 = fig.add_subplot(gs[0, 1])  # Top right - Corona crisis

    # Define colors for different terms
    colors = {30: "black", 180: "teal", 360: "cornflowerblue"}
    line_widths = {30: 0.8, 180: 0.8, 360: 0.8}

    # Plot main data for all terms
    for term in [30, 180, 360]:
        term_financial = financial_data[financial_data["term"] == term]
        term_corona = corona_data[corona_data["term"] == term]

        if not term_financial.empty:
            ax1.plot(
                term_financial["date"],
                term_financial["crash_prob_smoothed"],
                color=colors[term],
                linewidth=line_widths[term],
                solid_capstyle="round",
                zorder=2,
                label=f"{term} days",
            )

        if not term_corona.empty:
            ax2.plot(
                term_corona["date"],
                term_corona["crash_prob_smoothed"],
                color=colors[term],
                linewidth=line_widths[term],
                solid_capstyle="round",
                zorder=2,
            )

    # Set x-axis limits with margins
    left_margin_ax1 = pd.Timedelta(days=30)
    right_margin_ax1 = pd.Timedelta(days=30)
    left_margin_ax2 = pd.Timedelta(days=30)
    right_margin_ax2 = pd.Timedelta(days=30)

    # Set y-axis limits for main plots
    y_max = 20
    y_min = 0

    # X-axis ticks for financial crisis (2006-2010)
    ax1.set_xticks([pd.to_datetime(f"{year}-01-01") for year in range(2006, 2011)])
    ax1.set_xticklabels(["2006", "", "2008", "", "2010"])

    # X-axis ticks for corona crisis (2018-2022)
    ax2.set_xticks([pd.to_datetime(f"{year}-01-01") for year in range(2018, 2023)])
    ax2.set_xticklabels(["2018", "", "2020", "", "2022"])

    # Y-axis ticks for top row
    upper_major_steps = 5
    upper_minor_steps = 1
    y_major_ticks = [
        i * upper_major_steps
        for i in range(
            math.floor(y_min / upper_major_steps),
            math.ceil(y_max / upper_major_steps) + 1,
        )
    ]
    y_minor_ticks = [
        i * upper_minor_steps
        for i in range(
            math.floor(y_min / upper_minor_steps),
            math.ceil(y_max / upper_minor_steps) + 1,
        )
    ]

    # Set x-axis limits
    ax1.set_xlim(
        financial_data["date"].min() - left_margin_ax1,
        financial_data["date"].max() + right_margin_ax1,
    )
    ax2.set_xlim(
        corona_data["date"].min() - left_margin_ax2,
        corona_data["date"].max() + right_margin_ax2,
    )

    # Left column gets y-labels, right column gets ticks only
    ax1.set_yticks(y_major_ticks)
    ax1.set_yticks(y_minor_ticks, minor=True)
    ax2.set_yticks(y_major_ticks)
    ax2.set_yticks(y_minor_ticks, minor=True)

    ax2.set_yticklabels([])

    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)

    # Y-axis setup for difference plot
    all_diffs = []
    for term in [30, 180, 360]:
        term_financial = financial_data[financial_data["term"] == term]
        if not term_financial.empty:
            diff = (
                term_financial["crash_prob_monthly_mean"]
                - term_financial["crash_martin"]
            )
            all_diffs.extend(diff.dropna().values)

    if all_diffs:
        diff_max = max(all_diffs) * 1.2
        actual_min = min(all_diffs)
        margin = max(1.5, abs(actual_min) * 0.3)
        diff_min = actual_min - margin

        # Calculate the range of differences
        diff_range = diff_max - diff_min
        target_ticks = 2
        rough_step = diff_range / target_ticks

        # Round to nice numbers
        nice_steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]
        major_steps = min(nice_steps, key=lambda x: abs(x - rough_step))
        minor_steps = major_steps / 4

        diff_major_ticks = [
            i * major_steps
            for i in range(
                math.floor(diff_min / major_steps),
                math.ceil(diff_max / major_steps) + 1,
            )
        ]
        diff_minor_ticks = [
            i * minor_steps
            for i in range(
                math.floor(diff_min / minor_steps),
                math.ceil(diff_max / minor_steps) + 1,
            )
            if i * minor_steps not in diff_major_ticks
        ]

    # Style all axes
    style_axis_ticks(
        ax1,
        ax2,
        major_length=3,
        minor_length=2,
        minor_width=0.7,
        major_width=0.8,
    )

    # Add light grey vertical lines at labeled years
    labeled_years_ax1 = [
        pd.to_datetime("2008-01-01"),
        pd.to_datetime("2010-01-01"),
    ]
    labeled_years_ax2 = [
        pd.to_datetime("2020-01-01"),
        pd.to_datetime("2022-01-01"),
    ]

    for year_date in labeled_years_ax1:
        ax1.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1)

    for year_date in labeled_years_ax2:
        ax2.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1)

    # Style spines
    for ax in [ax1, ax2]:
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.8)
        ax.grid(False)
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Hide connecting spines
    ax1.spines["right"].set_color("black")
    ax1.spines["right"].set_linewidth(0.6)
    ax2.spines["left"].set_color("black")
    ax2.spines["left"].set_linewidth(0.6)

    # Apply formatting
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))

    # Add legend to the left panel
    ax1.legend(loc="upper left", frameon=False, fontsize=8)

    plt.tight_layout()

    # Save with high quality
    fname = Path(out_dir) / f"crash_prob_crisis.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {fname}")


def style_axis_ticks(
    ax1,
    ax2,
    ax_diff=None,
    major_length=4,
    major_width=1,
    minor_length=2,
    minor_width=0.8,
):
    """Apply consistent tick styling to both axes of a broken axis plot."""

    # Major ticks
    ax1.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax1.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        left=True,
        right=False,
    )
    ax2.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax2.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        left=False,
        right=True,
    )

    # Minor ticks
    ax1.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax1.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        left=True,
        right=False,
    )
    ax2.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax2.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        left=False,
        right=True,
    )

    # Style ax_diff if provided
    if ax_diff is not None:
        ax_diff.tick_params(
            axis="x",
            which="major",
            length=minor_length,
            width=major_width,
            color="black",
            direction="in",
            top=True,
            bottom=True,
        )
        ax_diff.tick_params(
            axis="y",
            which="major",
            length=major_length,
            width=major_width,
            color="black",
            direction="in",
            left=True,
            right=False,
        )
        ax_diff.tick_params(
            axis="y",
            which="minor",
            length=minor_length,
            width=minor_width,
            color="black",
            direction="in",
            left=True,
            right=False,
        )


def create_latex_table_replication(merged_monthly, df_daily):
    """
    Create summary table and export to LaTeX using pd.to_latex()
    """
    # Filter data to before 2012-01-31
    cutoff_date = pd.to_datetime("2012-01-31")
    merged_monthly = merged_monthly[
        merged_monthly["year_month"].dt.to_timestamp() <= cutoff_date
    ].copy()
    df_daily = df_daily[df_daily["date"] <= cutoff_date].copy()

    # Check if puts data is available
    has_puts = (
        "num_puts_near" in df_daily.columns and "num_puts_next" in df_daily.columns
    )

    if has_puts:
        # Add total puts column to daily data
        df_daily["total_puts"] = df_daily["num_puts_near"] + df_daily["num_puts_next"]

        # Aggregate puts data to monthly
        puts_monthly = (
            df_daily.groupby(["year_month", "term"])
            .agg({"total_puts": "mean"})
            .reset_index()
        )
        puts_monthly.columns = ["year_month", "term", "avg_total_puts"]

        # Merge with monthly data
        merged_monthly = pd.merge(
            merged_monthly, puts_monthly, on=["year_month", "term"], how="left"
        )

    # Add time period flag
    merged_monthly["year"] = merged_monthly["year_month"].dt.to_timestamp().dt.year
    merged_monthly["pre_2004"] = merged_monthly["year"] < 2004

    # Clean data - only observations with benchmark data
    clean_data = merged_monthly.dropna(subset=["crash_martin"]).copy()

    # Calculate statistics by term
    table_data = []

    for term in sorted(clean_data["term"].unique()):
        term_data = clean_data[clean_data["term"] == term]

        # Overall stats
        row = {
            "Term": term,
            "Crash_Prob_Mean": term_data["crash_prob_monthly_mean"].mean(),
            "Crash_Prob_Std": term_data["crash_prob_monthly_mean"].std(),
            "Diff_Martin_Mean": term_data["difference_pp"].mean(),
            "Diff_Martin_Std": term_data["difference_pp"].std(),
            "Near_Extrap": term_data["extrapolation_ratio_near"].mean(),
            "Next_Extrap": term_data["extrapolation_ratio_next"].mean(),
        }

        row["Near_Extrap"] *= 100
        row["Next_Extrap"] *= 100

        # Puts data
        if has_puts:
            row["Avg_Puts"] = term_data["avg_total_puts"].mean()

        # Pre-2004 stats
        pre_2004 = term_data[term_data["pre_2004"]]
        if len(pre_2004) > 0:
            if has_puts:
                row["Pre_2004_Puts"] = pre_2004["avg_total_puts"].mean()
            row["Pre_2004_Diff"] = pre_2004["abs_difference_pp"].mean()

        # Post-2004 stats
        post_2004 = term_data[~term_data["pre_2004"]]
        if len(post_2004) > 0:
            if has_puts:
                row["Post_2004_Puts"] = post_2004["avg_total_puts"].mean()
            row["Post_2004_Diff"] = post_2004["abs_difference_pp"].mean()

        table_data.append(row)

    # Create DataFrame and export to LaTeX
    table_df = pd.DataFrame(table_data)
    latex_output = table_df.to_latex(index=False, float_format="%.2f")

    return latex_output


def create_latex_table_total(merged_monthly, df_daily):
    """
    Create summary table and export to LaTeX using pd.to_latex()
    """
    # Filter data to before 2012-01-31
    cutoff_date = pd.to_datetime("2012-01-31")

    # Check if puts data is available
    has_puts = (
        "num_puts_near" in df_daily.columns and "num_puts_next" in df_daily.columns
    )

    if has_puts:
        # Add total puts column to daily data
        df_daily["total_puts"] = df_daily["num_puts_near"] + df_daily["num_puts_next"]

        # Aggregate puts data to monthly
        puts_monthly = (
            df_daily.groupby(["year_month", "term"])
            .agg({"total_puts": "mean"})
            .reset_index()
        )
        puts_monthly.columns = ["year_month", "term", "avg_total_puts"]

        # Merge with monthly data
        merged_monthly = pd.merge(
            merged_monthly, puts_monthly, on=["year_month", "term"], how="left"
        )

    # Split data into three periods
    total = merged_monthly.copy()
    replication = merged_monthly[
        merged_monthly["year_month"].dt.to_timestamp() <= cutoff_date
    ].copy()
    extension = merged_monthly[
        merged_monthly["year_month"].dt.to_timestamp() > cutoff_date
    ].copy()

    # Clean data - only observations with crash probability data
    total_clean = total.dropna(subset=["crash_prob_monthly_mean"]).copy()
    replication_clean = replication.dropna(subset=["crash_prob_monthly_mean"]).copy()
    extension_clean = extension.dropna(subset=["crash_prob_monthly_mean"]).copy()

    # Calculate statistics by term
    table_data = []

    for term in sorted(total_clean["term"].unique()):
        # Get data for each period
        total_term = total_clean[total_clean["term"] == term]
        replication_term = replication_clean[replication_clean["term"] == term]
        extension_term = extension_clean[extension_clean["term"] == term]

        # Total period stats
        row = {
            "Term": term,
            "Total_Mean": total_term["crash_prob_monthly_mean"].mean(),
            "Total_Std": total_term["crash_prob_monthly_mean"].std(),
        }

        if has_puts:
            row["Total_Puts"] = total_term["avg_total_puts"].mean()

        # Replication period stats
        if len(replication_term) > 0:
            row["Replication_Mean"] = replication_term["crash_prob_monthly_mean"].mean()
            row["Replication_Std"] = replication_term["crash_prob_monthly_mean"].std()
            if has_puts:
                row["Replication_Puts"] = replication_term["avg_total_puts"].mean()

        # Extension period stats
        if len(extension_term) > 0:
            row["Extension_Mean"] = extension_term["crash_prob_monthly_mean"].mean()
            row["Extension_Std"] = extension_term["crash_prob_monthly_mean"].std()
            if has_puts:
                row["Extension_Puts"] = extension_term["avg_total_puts"].mean()

        table_data.append(row)

    # Create DataFrame and export to LaTeX
    table_df = pd.DataFrame(table_data)
    latex_output = table_df.to_latex(index=False, float_format="%.2f")

    return latex_output


if __name__ == "__main__":
    df_daily, df_monthly = load_and_process_crash_data(
        DEFAULT_CSV_PATH_OWN, DEFAULT_CSV_PATH_MARTIN
    )
    save_crash_plots_diff(df_daily)
    save_crash_plots_crisis_comparison(df_daily)
    table = create_latex_table_replication(merged_monthly=df_monthly, df_daily=df_daily)
    print(table)
    table_two = create_latex_table_total(merged_monthly=df_monthly, df_daily=df_daily)
    print(table_two)
