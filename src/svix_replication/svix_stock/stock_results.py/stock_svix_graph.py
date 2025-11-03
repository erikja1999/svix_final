from __future__ import annotations
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
import pyreadr
from scipy.stats import ks_2samp, pearsonr, spearmanr, skew, kurtosis

# ---------------------------------------------------------------------------
# Configuration matching VIX graphs
# ---------------------------------------------------------------------------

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


DEFAULT_PICKLE_PATH_OWN_STOCK_SVIX = Path(
    "data/cache/final_variance_indices_1996_2023.pkl"
)
DEFAULT_RDATA_PATH_MARTIN = Path("data/SVIX_replication_data.Rdata")


def load_data(path_own: Path, path_martin: Path) -> pd.DataFrame:
    df_own = pd.read_pickle(path_own)

    result_paper = pyreadr.read_r(path_martin)
    martin_daily = result_paper["data.daily"].copy()
    martin_daily["date"] = pd.to_datetime(martin_daily["date"])
    martin_daily = martin_daily.rename(
        columns={"basket.svix2": "variance_index_martin"}
    )
    martin_daily["variance_index_martin"] *= 100
    break_date = martin_daily["date"].max()
    print(f"{break_date}")

    df_own_30 = df_own[df_own["term"] == 30][
        ["date", "variance_index_compustat"]
    ].copy()
    df_own_30 = df_own_30.rename(columns={"variance_index_compustat": "variance_index"})
    df_own_30["date"] = pd.to_datetime(df_own_30["date"])
    df_own_30["variance_index"] *= 100

    df = pd.merge(
        df_own_30,
        martin_daily[martin_daily["date"] <= pd.to_datetime("2014-08-29")][
            ["date", "variance_index_martin"]
        ],
        on=["date"],
        how="left",
    )

    df["term"] = 30
    return df


def save_term_plots_diff(
    df: pd.DataFrame,
    break_date: str,
    out_dir: str = "data/graphs",
):
    """
    Plot variance index vs. date with broken y-axis to show both normal range and spikes
    """
    os.makedirs(out_dir, exist_ok=True)

    # Convert break_date to datetime
    real_break_date = pd.to_datetime(break_date)

    # Split data into two periods
    replication_data = df[df["date"] <= real_break_date].copy()
    extension_data = df[df["date"] > real_break_date].copy()

    print(
        f"Martin data date range in replication_data: {replication_data['date'].min()} to {replication_data['date'].max()}"
    )
    print(
        f"Number of Martin data points: {replication_data['variance_index_martin'].dropna().count()}"
    )
    print(f"Break date: {break_date}")

    # Calculate time proportions
    replication_days = (
        replication_data["date"].max() - replication_data["date"].min()
    ).days
    extension_days = (extension_data["date"].max() - extension_data["date"].min()).days
    total_days = replication_days + extension_days

    # Calculate width ratios
    replication_ratio = replication_days / total_days
    extension_ratio = extension_days / total_days

    print(f"Replication: {replication_ratio}")
    print(f"extension_ratio: {extension_ratio}")

    # Define y-axis breaks
    y_break = 42
    y_break_upper = 95  # Start of upper range
    y_max = df["variance_index"].max() * 1.05
    y_min = 0

    # Create figure with broken axis (3 rows: upper spikes, lower normal, difference)
    fig = plt.figure(figsize=(12, 4))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=[replication_ratio, extension_ratio],
        height_ratios=[
            1,
            4,
        ],
        hspace=0.02,
        wspace=0.015,
    )

    # Lower range plots (normal data)
    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])

    # Upper range plots (spikes)
    ax1_high = fig.add_subplot(gs[0, 0])
    ax2_high = fig.add_subplot(gs[0, 1])

    # Plot data on upper axes (spikes)
    ax1_high.plot(
        replication_data["date"],
        replication_data["variance_index"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )
    ax1_high.plot(
        replication_data["date"],
        replication_data["variance_index_martin"],
        color="cornflowerblue",
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )
    ax2_high.plot(
        extension_data["date"],
        extension_data["variance_index"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )

    # Plot data on lower axes (normal range)
    ax1.plot(
        replication_data["date"],
        replication_data["variance_index"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )
    ax1.plot(
        replication_data["date"],
        replication_data["variance_index_martin"],
        color="cornflowerblue",
        linewidth=1.2,
        solid_capstyle="round",
        zorder=1,
    )
    ax2.plot(
        extension_data["date"],
        extension_data["variance_index"],
        color="black",
        linewidth=0.4,
        solid_capstyle="round",
        zorder=2,
    )

    # Set x-axis limits
    left_margin = pd.Timedelta(days=100)
    right_margin = pd.Timedelta(days=100)

    for ax in [ax1, ax1_high]:
        ax.set_xlim(
            replication_data["date"].min() - left_margin,
            replication_data["date"].max(),
        )

    first_ext_date = extension_data["date"].min()

    ax2.set_xlim(first_ext_date, extension_data["date"].max() + right_margin)
    ax2_high.set_xlim(ax2.get_xlim())

    for ax in (ax2, ax2_high):
        ax.set_xmargin(0)
        ax.margins(x=0)
        ax2_high.tick_params(labelbottom=False)

    # Set y-axis limits
    ax1.set_ylim(y_min, y_break)
    ax2.set_ylim(y_min, y_break)
    ax1_high.set_ylim(y_break_upper, y_max)
    ax2_high.set_ylim(y_break_upper, y_max)

    # X-axis ticks
    ax1_ticks = [pd.to_datetime(f"{year}-01-01") for year in range(1996, 2015, 1)]
    ax1_labels = [f"{year}" if year % 5 == 0 else "" for year in range(1996, 2015, 1)]

    ax2_ticks = [pd.to_datetime(f"{year}-01-01") for year in range(2015, 2025, 1)]
    ax2_labels = [f"{year}" if year % 5 == 0 else "" for year in range(2015, 2025, 1)]

    ax1.set_xticks(ax1_ticks)
    ax2.set_xticks(ax2_ticks)
    ax1_high.set_xticks(ax1_ticks)
    ax2_high.set_xticks(ax2_ticks)

    # Remove x-axis labels from upper plots
    ax1_high.set_xticklabels([])
    ax2_high.set_xticklabels([])

    # Y-axis ticks for lower plots
    y_major_ticks_low = [10, 20, 30, 40]
    y_minor_ticks_low = [5, 15, 25, 35]

    ax1.set_yticks(y_major_ticks_low)
    ax1.set_yticks(y_minor_ticks_low, minor=True)
    ax2.set_yticks(y_major_ticks_low)
    ax2.set_yticks(y_minor_ticks_low, minor=True)
    ax2.set_yticklabels([])

    # Y-axis ticks for upper plots
    y_major_ticks_high = [200, 400, 600]
    y_minor_ticks_high = [100, 300, 500]

    ax1_high.set_yticks(y_major_ticks_high)
    ax1_high.set_yticks(y_minor_ticks_high, minor=True)
    ax2_high.set_yticks(y_major_ticks_high)
    ax2_high.set_yticks(y_minor_ticks_high, minor=True)
    ax2_high.set_yticklabels([])

    # Style all axes
    style_axis_ticks(
        ax1,
        ax2,
        None,
        ax1_high,
        ax2_high,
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
        ax1_high.axvline(
            year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
        )

    for year_date in labeled_years_ax2:
        ax2.axvline(year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1)
        ax2_high.axvline(
            year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
        )

    # Style spines
    for ax in [ax1, ax2, ax1_high, ax2_high]:
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.8)
        ax.grid(False)
        ax.set_xlabel("")
        ax.set_ylabel("")

    # Hide connecting spines between left and right panels
    ax1.spines["right"].set_color("black")
    ax1.spines["right"].set_linewidth(0.6)
    ax2.spines["left"].set_color("black")
    ax2.spines["left"].set_linewidth(0.6)

    ax1_high.spines["right"].set_color("black")
    ax1_high.spines["right"].set_linewidth(0.6)
    ax2_high.spines["left"].set_color("black")
    ax2_high.spines["left"].set_linewidth(0.6)

    ax1.set_xticklabels(ax1_labels)
    ax2.set_xticklabels(ax2_labels)

    # Apply formatting
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))
    ax1_high.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))

    # Save with high quality
    fname = Path(out_dir) / f"stock_svix_30.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {fname}")


def style_axis_ticks(
    ax1,
    ax2,
    ax_diff=None,
    ax1_high=None,
    ax2_high=None,
    major_length=4,
    major_width=1,
    minor_length=2,
    minor_width=0.8,
):
    """Apply consistent tick styling to all axes of a broken axis plot."""

    # Style main lower axes
    ax1.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=False,
        bottom=True,
    )
    ax1.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=False,
        bottom=True,
    )
    ax1.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=False,
        bottom=True,
    )
    ax1.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        right=False,
    )

    ax2.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=False,
        bottom=True,
        left=False,
    )
    ax2.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=False,
        bottom=True,
        left=False,
    )
    ax2.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=False,
        bottom=True,
        left=False,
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

    # Style upper axes
    ax1_high.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=True,
        bottom=False,
    )
    ax1_high.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
    )
    ax1_high.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=True,
        bottom=False,
    )
    ax1_high.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
    )

    ax2_high.tick_params(
        axis="x",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        top=True,
        bottom=False,
        left=False,
    )
    ax2_high.tick_params(
        axis="y",
        which="major",
        length=major_length,
        width=major_width,
        color="black",
        direction="in",
        left=False,
        labelleft=False,
    )
    ax2_high.tick_params(
        axis="x",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        top=True,
        bottom=False,
        left=False,
    )
    ax2_high.tick_params(
        axis="y",
        which="minor",
        length=minor_length,
        width=minor_width,
        color="black",
        direction="in",
        left=False,
        right=True,
    )

    # Adjust tick positions
    ax1.tick_params(axis="y", left=True, right=False)
    ax2.tick_params(axis="y", left=False, right=True)

    if ax1_high is not None and ax2_high is not None:
        ax1_high.tick_params(axis="y", left=True, right=False)
        ax2_high.tick_params(axis="y", left=False, right=True)

    # Style difference plot


if __name__ == "__main__":
    df = load_data(DEFAULT_PICKLE_PATH_OWN_STOCK_SVIX, DEFAULT_RDATA_PATH_MARTIN)

    # Perform distribution analysis
    # distribution_results = analyze_lower_bound_distributions_by_term(df)
    # summary_df = save_distribution_summary_table(distribution_results)

    save_term_plots_diff(df, break_date="2014-08-29")
