from __future__ import annotations
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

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


DEFAULT_CBOE_PATH = Path("data/source/cboe_vix.csv")
DEFAULT_SVIX_PATH = Path("data/results/20250802_162645_new_debug_full_time.csv")


def load_and_merge_data(
    cboe_path: Path, svix_path: Path, term_days: int = 30
) -> pd.DataFrame:
    """
    Load VIX and SVIX data, merge them, and calculate differences.

    Args:
        cboe_path: Path to CBOE VIX CSV file
        svix_path: Path to SVIX results CSV file
        term_days: Term in days for SVIX data (default 30)

    Returns:
        DataFrame with columns: DATE, vix, svix, difference
    """
    # Load CBOE VIX data
    df_vix = pd.read_csv(cboe_path, parse_dates=["DATE"])
    df_vix = df_vix[["DATE", "CLOSE"]].rename(columns={"CLOSE": "vix"})
    print("VIX data loaded:")
    print(df_vix.describe())
    print(f"VIX date range: {df_vix['DATE'].min()} to {df_vix['DATE'].max()}")

    # Load SVIX data
    df_svix = pd.read_csv(svix_path, parse_dates=["date"])
    df_svix.info()
    df_svix = df_svix[df_svix["term"] == term_days][["date", "svix"]].copy()
    df_svix = df_svix.rename(columns={"date": "DATE"})
    print("\nSVIX data loaded:")
    print(df_svix.describe())
    print(f"SVIX date range: {df_svix['DATE'].min()} to {df_svix['DATE'].max()}")

    # Merge datasets
    merged = pd.merge(df_vix, df_svix, on="DATE", how="inner")
    merged["difference"] = merged["vix"] - merged["svix"]

    print(f"\nMerged data:")
    print(f"Total data points: {len(merged)}")
    print(f"Merged date range: {merged['DATE'].min()} to {merged['DATE'].max()}")
    print(merged.describe())

    return merged


def save_vix_svix_comparison(
    df: pd.DataFrame, out_dir: str = "data/graphs", break_date="2012-01-31"
):
    """
    Create a 2x2 comparison plot:
    - Top left: VIX & SVIX replication period (1996-2012)
    - Top right: VIX & SVIX extension period (2013-2024)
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
    ax1 = fig.add_subplot(gs[0, 0])  # VIX & SVIX replication period
    ax2 = fig.add_subplot(gs[0, 1])  # VIX & SVIX extension period
    ax1_diff = fig.add_subplot(gs[1, 0])  # Difference replication period
    ax2_diff = fig.add_subplot(gs[1, 1])  # Difference extension period

    # Plot VIX and SVIX together in top panels
    # Top left: Replication period (1996-2012)
    ax1.plot(
        replication_data["DATE"],
        replication_data["vix"],
        color="cornflowerblue",
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )
    ax1.plot(
        replication_data["DATE"],
        replication_data["svix"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )

    # Top right: Extension period (2013-2024)
    ax2.plot(
        extension_data["DATE"],
        extension_data["vix"],
        color="cornflowerblue",
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )
    ax2.plot(
        extension_data["DATE"],
        extension_data["svix"],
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
        solid_capstyle="round",
    )
    ax1_diff.axhline(0, color="grey", linewidth=0.3, alpha=0.7, zorder=0)

    # Bottom right: Difference extension period
    ax2_diff.plot(
        extension_data["DATE"],
        extension_data["difference"],
        color="black",
        linewidth=0.358,
        solid_capstyle="round",
    )
    ax2_diff.axhline(0, color="grey", linewidth=0.3, alpha=0.7, zorder=0)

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

    # Y-axis limits for VIX and SVIX (top row - same scale for comparison)
    y_max = max(df["vix"].max(), df["svix"].max()) * 1.075
    y_min = 0

    # Y-axis limits for difference plots (bottom row)
    diff_max = df["difference"].max() * 1.2
    actual_min = df["difference"].min()
    margin = max(1.5, abs(actual_min) * 0.3)
    diff_min = actual_min - margin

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
    ax1.set_xticklabels(labels_repl)
    ax2.set_xticks(years_ext)
    ax2.set_xticklabels(labels_ext)

    ax1_diff.set_xticks(years_repl)
    ax1_diff.set_xticklabels(labels_repl)  # No labels on bottom [""] * 17
    ax2_diff.set_xticks(years_ext)
    ax2_diff.set_xticklabels(labels_ext)  # No labels on bottom

    # Y-axis ticks for top row (VIX and SVIX)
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
        if i not in y_major_ticks
    ]

    # Left column gets y-labels, right column gets ticks only
    ax1.set_yticks(y_major_ticks)
    ax1.set_yticks(y_minor_ticks, minor=True)

    ax2.set_yticks(y_major_ticks)
    ax2.set_yticks(y_minor_ticks, minor=True)
    ax2.set_yticklabels([])

    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)

    # Y-axis ticks for bottom row (difference plots) - adaptive
    major_steps = 10
    minor_steps = 2

    diff_major_ticks = [
        i * major_steps
        for i in range(
            math.floor(diff_min / major_steps), math.ceil(diff_max / major_steps) + 1
        )
    ]
    diff_minor_ticks = [
        i * minor_steps
        for i in range(
            math.floor(diff_min / minor_steps), math.ceil(diff_max / minor_steps) + 1
        )
        if i * minor_steps not in diff_major_ticks
    ]

    ax1_diff.set_yticks(diff_major_ticks)
    ax1_diff.set_yticks(diff_minor_ticks, minor=True)

    ax2_diff.set_yticks(diff_major_ticks)
    ax2_diff.set_yticks(diff_minor_ticks, minor=True)
    ax2_diff.set_yticklabels([])

    ax1_diff.set_ylim(diff_min, diff_max)
    ax2_diff.set_ylim(diff_min, diff_max)

    # Style all axes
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

    for year_date in labeled_years_ax2:
        ax2.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1)

    for year_date in labeled_years_ax1:
        ax1_diff.axvline(
            year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
        )

    for year_date in labeled_years_ax2:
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
    ax2_diff.spines["right"].set_color("black")
    ax2_diff.spines["right"].set_linewidth(0.6)

    # Apply formatters
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))
    ax1_diff.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))

    plt.tight_layout()

    # Save with high quality
    fname = Path(out_dir) / "vix_svix_comparison.png"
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


if __name__ == "__main__":
    # Load and merge data
    df = load_and_merge_data(DEFAULT_CBOE_PATH, DEFAULT_SVIX_PATH, term_days=30)

    # Create the comparison plot
    save_vix_svix_comparison(df)

    # Print summary statistics
    print(f"\nSUMMARY STATISTICS:")
    print(f"Data points: {len(df)}")
    print(f"Date range: {df['DATE'].min()} to {df['DATE'].max()}")
    print(f"VIX mean: {df['vix'].mean():.2f}, std: {df['vix'].std():.2f}")
    print(f"SVIX mean: {df['svix'].mean():.2f}, std: {df['svix'].std():.2f}")
    print(
        f"Difference mean: {df['difference'].mean():.3f}, std: {df['difference'].std():.3f}"
    )
    print(f"Correlation: {df['vix'].corr(df['svix']):.4f}")
