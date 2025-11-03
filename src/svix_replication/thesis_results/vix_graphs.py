from __future__ import annotations
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr, kendalltau, ks_2samp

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


#  20250725_113609_new
DEFAULT_CBOE_PATH = Path("data/source/cboe_vix.csv")
DEFAULT_OWN_PATH = Path("data/results/20250802_162645_new_debug_full_time.csv")


def load_and_merge_vix_replication_data(
    cboe_path: Path, own_path: Path, term_days: int = 30
) -> pd.DataFrame:
    """
    Load CBOE VIX and own VIX replication data, merge them, and calculate differences.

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
    print("CBOE VIX data loaded:")
    print(df_cboe.describe())
    print(f"CBOE VIX date range: {df_cboe['DATE'].min()} to {df_cboe['DATE'].max()}")

    # Load own VIX replication data
    df_own = pd.read_csv(own_path, parse_dates=["date"])
    df_own = df_own[df_own["term"] == term_days][["date", "vix"]].copy()
    df_own = df_own.rename(columns={"date": "DATE", "vix": "own_vix"})
    print("\nOwn VIX replication data loaded:")
    print(df_own.describe())
    print(f"Own VIX date range: {df_own['DATE'].min()} to {df_own['DATE'].max()}")

    # Merge datasets
    merged = pd.merge(df_cboe, df_own, on="DATE", how="inner")
    merged["difference"] = merged["own_vix"] - merged["cboe_vix"]

    print(f"\nMerged data:")
    print(f"Total data points: {len(merged)}")
    print(f"Merged date range: {merged['DATE'].min()} to {merged['DATE'].max()}")
    print(merged.describe())

    return merged


def save_vix_replication_comparison(
    df: pd.DataFrame, out_dir: str = "data/graphs", break_date="2012-12-31"
):
    """
    Create a 2x2 comparison plot:
    - Top left: CBOE VIX & Own VIX replication period (1996-2012)
    - Top right: CBOE VIX & Own VIX extension period (2013-2024)
    - Bottom left: Difference replication period
    - Bottom right: Difference extension period
    """
    os.makedirs(out_dir, exist_ok=True)

    # Convert break_date to datetime
    break_date = pd.to_datetime(break_date)

    # Split data into two periods
    replication_data = df[df["DATE"] <= break_date].copy()
    extension_data = df[df["DATE"] > break_date].copy()

    # Calculate time proportions
    replication_days = (
        replication_data["DATE"].max() - replication_data["DATE"].min()
    ).days
    extension_days = (extension_data["DATE"].max() - extension_data["DATE"].min()).days
    total_days = replication_days + extension_days

    # Calculate width ratios
    replication_ratio = replication_days / total_days
    extension_ratio = extension_days / total_days

    # Create figure with 2x2 subplot grid
    fig = plt.figure(figsize=(12, 4))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[replication_ratio, extension_ratio],
        height_ratios=[2, 1],
        hspace=0.15,
        wspace=0.015,
    )

    # Define the 2x2 layout
    ax1 = fig.add_subplot(gs[0, 0])  # CBOE VIX & Own VIX replication period
    ax2 = fig.add_subplot(gs[0, 1])  # CBOE VIX & Own VIX extension period
    ax1_diff = fig.add_subplot(gs[1, 0])  # Difference replication period
    ax2_diff = fig.add_subplot(gs[1, 1])  # Difference extension period

    # Plot CBOE VIX and Own VIX together in top panels
    # Top left: Replication period (1996-2012)
    ax1.plot(
        replication_data["DATE"],
        replication_data["cboe_vix"],
        color="cornflowerblue",
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )
    ax1.plot(
        replication_data["DATE"],
        replication_data["own_vix"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )

    # Top right: Extension period (2013-2024)
    ax2.plot(
        extension_data["DATE"],
        extension_data["cboe_vix"],
        color="cornflowerblue",
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )
    ax2.plot(
        extension_data["DATE"],
        extension_data["own_vix"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )

    # Plot differences in bottom panels
    # Bottom left: Difference replication period
    ax1_diff.plot(
        replication_data["DATE"],
        replication_data["difference"],
        color="black",
        linewidth=0.358,
        alpha=1,
        solid_capstyle="round",
    )
    ax1_diff.axhline(0, color="grey", linewidth=0.8, alpha=0.7)

    # Bottom right: Difference extension period
    ax2_diff.plot(
        extension_data["DATE"],
        extension_data["difference"],
        color="black",
        linewidth=0.358,
        alpha=1,
        solid_capstyle="round",
    )
    ax2_diff.axhline(0, color="grey", linewidth=0.8, alpha=0.7)

    # Set x-axis limits with margins
    left_margin = pd.Timedelta(days=100)
    right_margin = pd.Timedelta(days=0)
    left_margin_ext = pd.Timedelta(days=0)
    right_margin_ext = pd.Timedelta(days=100)

    # X-axis limits for replication period (left column)
    for ax in [ax1, ax1_diff]:
        ax.set_xlim(
            replication_data["DATE"].min() - left_margin,
            replication_data["DATE"].max() + right_margin,
        )

    # X-axis limits for extension period (right column)
    for ax in [ax2, ax2_diff]:
        ax.set_xlim(
            extension_data["DATE"].min() - left_margin_ext,
            extension_data["DATE"].max() + right_margin_ext,
        )

    # Y-axis limits for CBOE VIX and Own VIX (top row - same scale for comparison)
    y_max = max(df["cboe_vix"].max(), df["own_vix"].max()) * 1.05
    y_min = 0

    # Y-axis limits for difference plots (bottom row)
    diff_max = df["difference"].max() * 1.075
    diff_min = df["difference"].min() * 1.075

    # X-axis ticks and labels
    years_repl = [pd.to_datetime(f"{year}-01-01") for year in range(1996, 2013)]
    years_ext = [pd.to_datetime(f"{year}-01-01") for year in range(2013, 2025)]

    labels_repl = [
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
    labels_ext = ["", "", "2015", "", "", "", "", "2020", "", "", "", ""]

    # Set x-axis ticks for all panels
    ax1.set_xticks(years_repl)
    ax1.set_xticklabels(labels_repl)  # No labels on top row
    ax2.set_xticks(years_ext)
    ax2.set_xticklabels(labels_ext)  # No labels on top row [""] * 12

    ax1_diff.set_xticks(years_repl)
    ax1_diff.set_xticklabels(labels_repl)
    ax2_diff.set_xticks(years_ext)
    ax2_diff.set_xticklabels(labels_ext)

    # Y-axis ticks for top row (CBOE VIX and Own VIX)
    upper_major_steps = 20
    upper_minor_steps = 5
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
        if i * upper_minor_steps not in y_major_ticks
    ]

    # Left column gets y-labels, right column gets ticks only
    ax1.set_yticks(y_major_ticks)
    ax1.set_yticks(y_minor_ticks, minor=True)

    ax2.set_yticks(y_major_ticks)
    ax2.set_yticks(y_minor_ticks, minor=True)
    ax2.set_yticklabels([])

    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)

    # Y-axis ticks for bottom row (difference plots)
    diff_major_steps = 4
    diff_minor_steps = 1

    diff_major_ticks = [
        i * diff_major_steps
        for i in range(
            math.floor(diff_min / diff_major_steps),
            math.ceil(diff_max / diff_major_steps) + 1,
        )
    ]
    diff_minor_ticks = [
        i * diff_minor_steps
        for i in range(
            math.floor(diff_min / diff_minor_steps),
            math.ceil(diff_max / diff_minor_steps) + 1,
        )
        if i * diff_minor_steps not in diff_major_ticks
    ]

    ax1_diff.set_yticks(diff_major_ticks)
    ax1_diff.set_yticks(diff_minor_ticks, minor=True)

    ax2_diff.set_yticks(diff_major_ticks)
    ax2_diff.set_yticks(diff_minor_ticks, minor=True)
    ax2_diff.set_yticklabels([])

    ax1_diff.set_ylim(diff_min, diff_max)
    ax2_diff.set_ylim(diff_min, diff_max)

    # Style all axes with custom function
    style_all_axes(
        ax1,
        ax2,
        ax1_diff,
        ax2_diff,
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
        ax1.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1)
        ax1_diff.axvline(
            year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
        )

    for year_date in labeled_years_ax2:
        ax2.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1)
        ax2_diff.axvline(
            year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
        )

    # Hide connecting spines
    ax1.spines["right"].set_color("black")
    ax1.spines["right"].set_linewidth(0.6)
    ax2.spines["left"].set_color("black")
    ax2.spines["left"].set_linewidth(0.6)
    ax1_diff.spines["right"].set_color("black")
    ax1_diff.spines["right"].set_linewidth(0.6)
    ax2_diff.spines["left"].set_color("black")
    ax2_diff.spines["left"].set_linewidth(0.6)

    # Apply formatters
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))
    ax1_diff.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))

    plt.tight_layout()

    # Save with high quality
    fname = Path(out_dir) / "vix_comparison.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {fname}")


def style_all_axes(
    ax1,
    ax2,
    ax1_diff,
    ax2_diff,
    major_length=4,
    major_width=1,
    minor_length=2,
    minor_width=0.8,
):
    """Apply consistent styling to all axes in a dual broken axis plot."""

    # All axes to style
    all_axes = [ax1, ax2, ax1_diff, ax2_diff]

    # Style spines for all axes
    for ax in all_axes:
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.8)
        ax.grid(False)
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Style main plot axes (ax1, ax2)
    _style_broken_axis_pair(
        ax1, ax2, major_length, major_width, minor_length, minor_width
    )

    # Style difference plot axes (ax1_diff, ax2_diff)
    _style_broken_axis_pair(
        ax1_diff, ax2_diff, major_length, major_width, minor_length, minor_width
    )


def _style_broken_axis_pair(
    ax_left, ax_right, major_length, major_width, minor_length, minor_width
):
    """Style a pair of broken axes (left and right parts)."""

    # Left axis styling
    ax_left.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax_left.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        left=True,
        right=False,
    )
    ax_left.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax_left.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        left=True,
        right=False,
    )

    # Right axis styling
    ax_right.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax_right.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        left=False,
        right=True,
    )
    ax_right.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=True,
        bottom=True,
    )
    ax_right.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        left=False,
        right=True,
    )


def save_rolling_correlation_plot(
    df: pd.DataFrame,
    window_1: int = 63,  # 3 months
    window_2: int = 252,  # 1 year
    window_3: int = 504,  # 2 years
    out_dir: str = "data/graphs",
    break_date="2012-12-31",
):
    """
    Create a rolling correlation plot with multiple windows in the same style as VIX comparison:
    - Top row: Multiple rolling correlations replication period (1996-2012)
    - Bottom row: Multiple rolling correlations extension period (2013-2024)

    Args:
        df: DataFrame with DATE, cboe_vix, own_vix columns
        window_1: First rolling window size in days (default 63 = 3 months)
        window_2: Second rolling window size in days (default 252 = 1 year)
        window_3: Third rolling window size in days (default 504 = 2 years)
        out_dir: Output directory for graphs
        break_date: Date to split replication vs extension periods
    """
    os.makedirs(out_dir, exist_ok=True)

    # Calculate rolling correlations for all windows
    df_corr = df.copy()
    windows = [window_1, window_2, window_3]
    # Sort windows in descending order (largest first)
    windows = sorted(windows, reverse=True)
    window_labels = [f"{w} day window" for w in windows]

    for window in windows:
        df_corr[f"rolling_corr_{window}"] = (
            df_corr["cboe_vix"].rolling(window=window).corr(df_corr["own_vix"])
        )

    # Drop NaN values from rolling calculation (keep rows where at least one correlation exists)
    # We'll handle NaN values per series when plotting

    # Convert break_date to datetime
    break_date = pd.to_datetime(break_date)

    # Split data into two periods
    replication_data = df_corr[df_corr["DATE"] <= break_date].copy()
    extension_data = df_corr[df_corr["DATE"] > break_date].copy()

    # Calculate time proportions
    replication_days = (
        replication_data["DATE"].max() - replication_data["DATE"].min()
    ).days
    extension_days = (extension_data["DATE"].max() - extension_data["DATE"].min()).days
    total_days = replication_days + extension_days

    # Calculate width ratios
    replication_ratio = replication_days / total_days
    extension_ratio = extension_days / total_days

    # Create figure with 1x2 subplot grid
    fig = plt.figure(figsize=(12, 4))
    gs = fig.add_gridspec(
        1,
        2,
        width_ratios=[replication_ratio, extension_ratio],
        hspace=0.15,
        wspace=0.015,
    )

    # Define the 1x2 layout
    ax1 = fig.add_subplot(gs[0, 0])  # Rolling correlations replication period
    ax2 = fig.add_subplot(gs[0, 1])  # Rolling correlations extension period

    # Define colors and line styles for different windows
    colors = ["black", "teal", "cornflowerblue"]
    linewidths = [0.9, 1.1, 1]
    alphas = [0.9, 1, 0.8]

    # Plot rolling correlations for each window
    for i, window in enumerate(windows):
        corr_col = f"rolling_corr_{window}"

        # Left: Replication period (1996-2012)
        repl_data_clean = replication_data.dropna(subset=[corr_col])
        if not repl_data_clean.empty:
            ax1.plot(
                repl_data_clean["DATE"],
                repl_data_clean[corr_col],
                color=colors[i],
                linewidth=linewidths[i],
                alpha=alphas[i],
                solid_capstyle="round",
                zorder=3 - i,  # Higher zorder for largest window (black line)
                label=f"{window_labels[i]}",
            )

        # Right: Extension period (2013-2024)
        ext_data_clean = extension_data.dropna(subset=[corr_col])
        if not ext_data_clean.empty:
            ax2.plot(
                ext_data_clean["DATE"],
                ext_data_clean[corr_col],
                color=colors[i],
                linewidth=linewidths[i],
                alpha=alphas[i],
                solid_capstyle="round",
                zorder=3 - i,
                label=f"{window_labels[i]}",
            )

    # Add horizontal reference lines
    for ax in [ax1, ax2]:
        ax.axhline(1.0, color="grey", linewidth=0.8, alpha=0.7, zorder=0)

    # Set x-axis limits with margins
    left_margin = pd.Timedelta(days=100)
    right_margin = pd.Timedelta(days=0)
    left_margin_ext = pd.Timedelta(days=0)
    right_margin_ext = pd.Timedelta(days=100)

    # X-axis limits for replication period (left)
    ax1.set_xlim(
        replication_data["DATE"].min() - left_margin,
        replication_data["DATE"].max() + right_margin,
    )

    # X-axis limits for extension period (right)
    ax2.set_xlim(
        extension_data["DATE"].min() - left_margin_ext,
        extension_data["DATE"].max() + right_margin_ext,
    )

    # Y-axis limits for correlation (focus on high correlations)
    all_corr_cols = [f"rolling_corr_{w}" for w in windows]
    all_corr_values = df_corr[all_corr_cols].values.flatten()
    all_corr_values = all_corr_values[~np.isnan(all_corr_values)]  # Remove NaN

    corr_min = 0.4
    corr_max = 1.025  # Cap at 1.005

    # X-axis ticks and labels (same as VIX comparison)
    years_repl = [pd.to_datetime(f"{year}-01-01") for year in range(1996, 2013)]
    years_ext = [pd.to_datetime(f"{year}-01-01") for year in range(2013, 2025)]

    labels_repl = [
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
    labels_ext = ["", "", "2015", "", "", "", "", "2020", "", "", "", ""]

    # Set x-axis ticks
    ax1.set_xticks(years_repl)
    ax1.set_xticklabels(labels_repl)
    ax2.set_xticks(years_ext)
    ax2.set_xticklabels(labels_ext)

    # Y-axis ticks for correlation
    corr_major_steps = 0.1
    corr_minor_steps = 0.025

    corr_major_ticks = [
        round(i * corr_major_steps, 3)
        for i in range(
            math.floor(corr_min / corr_major_steps),
            math.ceil(corr_max / corr_major_steps) + 1,
        )
    ]

    corr_minor_ticks = [
        round(i * corr_minor_steps, 3)
        for i in range(
            math.floor(corr_min / corr_minor_steps),
            math.ceil(corr_max / corr_minor_steps) + 1,
        )
        if round(i * corr_minor_steps, 3) not in corr_major_ticks
    ]

    # Left gets y-labels, right gets ticks only
    ax1.set_yticks(corr_major_ticks)
    ax1.set_yticks(corr_minor_ticks, minor=True)

    ax2.set_yticks(corr_major_ticks)
    ax2.set_yticks(corr_minor_ticks, minor=True)
    ax2.set_yticklabels([])

    ax1.set_ylim(corr_min, corr_max)
    ax2.set_ylim(corr_min, corr_max)

    # Style axes
    style_correlation_axes(ax1, ax2)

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
        ax1.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=0)

    for year_date in labeled_years_ax2:
        ax2.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=0)

    # Hide connecting spines
    ax1.spines["right"].set_color("black")
    ax1.spines["right"].set_linewidth(0.6)
    ax2.spines["left"].set_color("black")
    ax2.spines["left"].set_linewidth(0.6)

    # Apply number formatter
    def correlation_formatter(x, pos):
        """Format correlation values with appropriate precision."""
        return f"{x:.2f}"

    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(correlation_formatter))

    # Add legend to the right panel
    ax2.legend(loc="lower right", frameon=False, fontsize=8)

    plt.tight_layout()

    # Save with high quality
    fname = (
        Path(out_dir)
        / f"rolling_correlation_multi_{window_1}_{window_2}_{window_3}d.png"
    )
    fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {fname}")

    # Print summary statistics for each window
    print(f"\nMULTI-WINDOW ROLLING CORRELATION STATISTICS:")
    for window in windows:
        corr_col = f"rolling_corr_{window}"
        valid_corr = df_corr[corr_col].dropna()

        if not valid_corr.empty:
            print(f"\n{window}-day window:")
            print(f"  Mean: {valid_corr.mean():.4f}")
            print(f"  Std:  {valid_corr.std():.4f}")
            print(f"  Min:  {valid_corr.min():.4f}")
            print(f"  Max:  {valid_corr.max():.4f}")

            below_99 = (valid_corr < 0.99).sum()
            below_95 = (valid_corr < 0.95).sum()
            total_obs = len(valid_corr)

            print(f"  Below 0.99: {below_99} ({below_99/total_obs*100:.1f}%)")
            print(f"  Below 0.95: {below_95} ({below_95/total_obs*100:.1f}%)")


def style_correlation_axes(
    ax1, ax2, major_length=3, major_width=0.8, minor_length=2, minor_width=0.7
):
    """Apply consistent styling to correlation plot axes."""

    all_axes = [ax1, ax2]

    # Style spines for all axes
    for ax in all_axes:
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.8)
        ax.grid(False)
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Style both axes
    for ax in all_axes:
        ax.tick_params(
            axis="x",
            which="major",
            length=major_length,
            width=major_width,
            color="black",
            direction="in",
            top=True,
            bottom=True,
        )
        ax.tick_params(
            axis="x",
            which="minor",
            length=minor_length,
            width=minor_width,
            color="black",
            direction="in",
            top=True,
            bottom=True,
        )

    # Y-axis styling - left axis gets ticks on left, right axis gets ticks on right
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
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        left=False,
        right=True,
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


def analyze_vix_distributions(df: pd.DataFrame, out_dir: str = "data/graphs"):
    """
    Perform Kolmogorov-Smirnov test and create distribution comparison plots.

    Args:
        df: DataFrame with cboe_vix and own_vix columns
        out_dir: Output directory for plots
    """

    # Clean data: remove rows where either column has NaN values
    df_clean = df.dropna(subset=["cboe_vix", "own_vix"])

    # Perform two-sample KS test on cleaned data
    ks_statistic, ks_p_value = ks_2samp(df_clean["cboe_vix"], df_clean["own_vix"])

    print(f"\nKOLMOGOROV-SMIRNOV TEST RESULTS:")
    print(f"KS statistic: {ks_statistic:.4f}")
    print(f"P-value: {ks_p_value:.4f}")

    # Additional distribution statistics
    print(f"\nDISTRIBUTION COMPARISON:")
    print(
        f"CBOE VIX - Mean: {df['cboe_vix'].mean():.3f}, Std: {df['cboe_vix'].std():.3f}"
    )
    print(
        f"Own VIX  - Mean: {df['own_vix'].mean():.3f}, Std: {df['own_vix'].std():.3f}"
    )
    print(
        f"CBOE VIX - Median: {df['cboe_vix'].median():.3f}, IQR: {df['cboe_vix'].quantile(0.75) - df['cboe_vix'].quantile(0.25):.3f}"
    )
    print(
        f"Own VIX  - Median: {df['own_vix'].median():.3f}, IQR: {df['own_vix'].quantile(0.75) - df['own_vix'].quantile(0.25):.3f}"
    )

    # Skewness and kurtosis
    from scipy.stats import skew, kurtosis

    print(
        f"CBOE VIX - Skewness: {skew(df['cboe_vix']):.3f}, Kurtosis: {kurtosis(df['cboe_vix']):.3f}"
    )
    print(
        f"Own VIX  - Skewness: {skew(df['own_vix']):.3f}, Kurtosis: {kurtosis(df['own_vix']):.3f}"
    )

    return ks_statistic, ks_p_value


if __name__ == "__main__":
    # Load and merge data
    df = load_and_merge_vix_replication_data(
        DEFAULT_CBOE_PATH, DEFAULT_OWN_PATH, term_days=30
    )

    # Create the comparison plot
    save_vix_replication_comparison(df)

    # Create rolling correlation plot
    save_rolling_correlation_plot(df, window_1=252, window_2=100, window_3=30)

    # Calculate correlation measures
    pearson_corr = df["cboe_vix"].corr(df["own_vix"])
    spearman_corr = df["cboe_vix"].corr(df["own_vix"], method="spearman")
    kendall_corr = df["cboe_vix"].corr(df["own_vix"], method="kendall")

    # Alternative: Using scipy for p-values
    pearson_corr_scipy, pearson_p = pearsonr(df["cboe_vix"], df["own_vix"])
    spearman_corr_scipy, spearman_p = spearmanr(df["cboe_vix"], df["own_vix"])
    kendall_corr_scipy, kendall_p = kendalltau(df["cboe_vix"], df["own_vix"])

    # Add Kolmogorov-Smirnov test and distribution analysis
    ks_statistic, ks_p_value = analyze_vix_distributions(df)

    # Print summary statistics
    print(f"\nSUMMARY STATISTICS:")
    print(f"Data points: {len(df)}")
    print(f"Date range: {df['DATE'].min()} to {df['DATE'].max()}")
    print(
        f"CBOE VIX mean: {df['cboe_vix'].mean():.2f}, std: {df['cboe_vix'].std():.2f}"
    )
    print(f"Own VIX mean: {df['own_vix'].mean():.2f}, std: {df['own_vix'].std():.2f}")
    print(
        f"Difference mean: {df['difference'].mean():.3f}, std: {df['difference'].std():.3f}"
    )

    print(f"\nCORRELATION MEASURES:")
    print(f"Pearson correlation:  {pearson_corr_scipy:.4f} (p-value: {pearson_p:.2e})")
    print(
        f"Spearman correlation: {spearman_corr_scipy:.4f} (p-value: {spearman_p:.2e})"
    )
    print(f"Kendall's tau:        {kendall_corr_scipy:.4f} (p-value: {kendall_p:.2e})")

    print(f"\nDISTRIBUTION TESTS:")
    print(f"Kolmogorov-Smirnov:   {ks_statistic:.4f} (p-value: {ks_p_value:.4f})")

    # Additional statistics
    print(f"\nADDITIONAL METRICS:")
    print(f"Mean absolute error (MAE): {np.abs(df['difference']).mean():.3f}")
    print(
        f"Root mean squared error (RMSE): {np.sqrt((df['difference']**2).mean()):.3f}"
    )
    print(f"Max absolute difference: {np.abs(df['difference']).max():.3f}")
    print(f"R-squared (coefficient of determination): {pearson_corr_scipy**2:.4f}")
