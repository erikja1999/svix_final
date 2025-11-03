from __future__ import annotations
import os
import math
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


# Custom formatter for log scale
def log_formatter(x, pos):
    """Format numbers for log scale display."""
    if x >= 10:
        return f"{x:.0f}"
    elif x >= 1:
        return f"{x:.1f}"
    else:
        return f"{x:.2f}"


DEFAULT_STRATEGY_PATH = Path("data/results/strategy_output.csv")


def load_strategy_data(strategy_path: Path) -> pd.DataFrame:
    """
    Load investment strategy results.

    Args:
        strategy_path: Path to strategy results CSV

    Returns:
        DataFrame with strategy performance data
    """
    df = pd.read_csv(strategy_path, parse_dates=["date"])

    print("Strategy data loaded:")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Data points: {len(df)}")

    # Check available columns
    strategy_cols = [col for col in df.columns if "cumulative_return" in col]
    print(f"Available strategy columns: {strategy_cols}")

    return df


def save_strategy_performance_plot(
    df: pd.DataFrame, out_dir: str = "data/graphs", break_date="2012-01-31"
):
    """
    Create investment strategy performance plot with axis break.
    Single plot showing cumulative returns over time.
    """
    os.makedirs(out_dir, exist_ok=True)

    # Convert break_date to datetime
    break_date = pd.to_datetime(break_date)

    # Split data into two periods
    replication_data = df[df["date"] <= break_date].copy()
    extension_data = df[df["date"] > break_date].copy()

    if replication_data.empty or extension_data.empty:
        print("Warning: Missing data for one of the periods")
        return

    # Calculate time proportions
    replication_days = (
        replication_data["date"].max() - replication_data["date"].min()
    ).days
    extension_days = (extension_data["date"].max() - extension_data["date"].min()).days
    total_days = replication_days + extension_days

    # Calculate width ratios
    replication_ratio = replication_days / total_days
    extension_ratio = extension_days / total_days

    # Create figure with broken axis
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(12, 4),
        gridspec_kw={"width_ratios": [replication_ratio, extension_ratio]},
    )
    plt.subplots_adjust(wspace=0.015)

    # Plot replication period (left panel)
    ax1.plot(
        replication_data["date"],
        replication_data["cumulative_return_strategy_crsp_log"],
        color="black",
        linewidth=1,
        solid_capstyle="round",
        zorder=4,
        label="SVIX Strategy",
    )
    ax1.plot(
        replication_data["date"],
        replication_data["cumulative_return_market_crsp_log"],
        color="cornflowerblue",
        linewidth=1,
        solid_capstyle="round",
        zorder=3,
        label="S\\&P 500",
    )
    ax1.plot(
        replication_data["date"],
        replication_data["cumulative_return_risk_free"],
        color="teal",
        linewidth=1,
        solid_capstyle="round",
        zorder=2,
        label="Risk-Free",
    )

    # Plot extension period (right panel)
    ax2.plot(
        extension_data["date"],
        extension_data["cumulative_return_strategy_crsp_log"],
        color="black",
        linewidth=1.0,
        solid_capstyle="round",
        zorder=4,
    )
    ax2.plot(
        extension_data["date"],
        extension_data["cumulative_return_market_crsp_log"],
        color="cornflowerblue",
        linewidth=1.0,
        solid_capstyle="round",
        zorder=3,
    )
    ax2.plot(
        extension_data["date"],
        extension_data["cumulative_return_risk_free"],
        color="teal",
        linewidth=1,
        solid_capstyle="round",
        zorder=2,
    )

    # Set x-axis limits with margins
    left_margin = pd.Timedelta(days=100)
    right_margin = pd.Timedelta(days=0)
    left_margin_ax2 = pd.Timedelta(days=0)
    right_margin_ax2 = pd.Timedelta(days=100)

    ax1.set_xlim(
        replication_data["date"].min() - left_margin,
        replication_data["date"].max() + right_margin,
    )
    ax2.set_xlim(
        extension_data["date"].min() - left_margin_ax2,
        extension_data["date"].max() + right_margin_ax2,
    )

    # Set y-axis to log scale
    ax1.set_yscale("log")
    ax2.set_yscale("log")

    # Calculate y-axis limits (same for both panels)
    all_data_cols = [
        "cumulative_return_strategy_crsp_log",
        "cumulative_return_market_crsp_log",
        "cumulative_return_risk_free",
    ]
    available_cols = [col for col in all_data_cols if col in df.columns]

    if available_cols:
        y_min = df[available_cols].min().min() * 0.95
        y_max = df[available_cols].max().max() * 1.1
    else:
        y_min, y_max = 0.1, 100

    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)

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

    ax1.set_xticks(years_repl)
    ax1.set_xticklabels(labels_repl)
    ax2.set_xticks(years_ext)
    ax2.set_xticklabels(labels_ext)

    # Y-axis ticks (log scale)
    # Define specific major ticks you want
    desired_major_ticks = [0.1, 1, 1.5, 2, 3, 5, 10, 100]

    # Filter to only include ticks within data range
    major_ticks = [t for t in desired_major_ticks if y_min <= t <= y_max]

    # Create minor ticks between major ticks (standard log scale minor ticks)
    minor_ticks = []
    for power in range(-2, 3):
        base_val = 10**power
        for mult in [2, 4, 6, 7, 8, 9]:  # Skip 1, 3, 5 as they're major ticks
            tick_val = base_val * mult
            if y_min <= tick_val <= y_max and tick_val not in major_ticks:
                minor_ticks.append(tick_val)

    ax1.set_yticks(major_ticks)
    ax1.set_yticks(minor_ticks, minor=True)
    ax2.set_yticks(major_ticks)
    ax2.set_yticks(minor_ticks, minor=True)
    ax2.set_yticklabels([])  # No labels on right panel

    # Style axes with consistent tick styling
    style_axis_ticks(
        ax1, ax2, major_length=3, minor_length=2, minor_width=0.7, major_width=0.8
    )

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

    # Apply formatters
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(log_formatter))

    # Add legend to left panel
    ax1.legend(
        loc="upper left",
        fontsize=8,
        frameon=False,
    )

    plt.tight_layout()

    # Save with high quality
    fname = Path(out_dir) / "investment_strategy.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {fname}")


def style_axis_ticks(
    ax1, ax2, major_length=4, major_width=1, minor_length=2, minor_width=0.8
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


def calculate_performance_metrics(df: pd.DataFrame, break_date="2012-01-31") -> dict:
    """Calculate performance metrics for the strategy."""
    break_date = pd.to_datetime(break_date)

    # Split periods
    repl_data = df[df["date"] <= break_date].copy()
    ext_data = df[df["date"] > break_date].copy()
    full_data = df.copy()

    results = {}

    for period_name, period_data in [
        ("Replication", repl_data),
        ("Extension", ext_data),
        ("Full", full_data),
    ]:
        if period_data.empty:
            continue

        # Calculate annualized returns (assuming daily data)
        days = len(period_data)
        years = days / 252  # Trading days per year

        if "cumulative_return_strategy_crsp_log" in period_data.columns:
            start_val = period_data["cumulative_return_strategy_crsp_log"].iloc[0]
            end_val = period_data["cumulative_return_strategy_crsp_log"].iloc[-1]
            strategy_annual_return = (end_val / start_val) ** (1 / years) - 1
        else:
            strategy_annual_return = np.nan

        if "cumulative_return_market_crsp_log" in period_data.columns:
            start_val = period_data["cumulative_return_market_crsp_log"].iloc[0]
            end_val = period_data["cumulative_return_market_crsp_log"].iloc[-1]
            market_annual_return = (end_val / start_val) ** (1 / years) - 1
        else:
            market_annual_return = np.nan

        results[period_name] = {
            "Strategy Annual Return": strategy_annual_return,
            "Market Annual Return": market_annual_return,
            "Excess Return": strategy_annual_return - market_annual_return,
            "Years": years,
        }

    return results


if __name__ == "__main__":
    # Load strategy data
    df = load_strategy_data(DEFAULT_STRATEGY_PATH)

    # Create the performance plot
    save_strategy_performance_plot(df)

    # Calculate and print performance metrics
    metrics = calculate_performance_metrics(df)

    print(f"\nPERFORMANCE METRICS:")
    for period, stats in metrics.items():
        print(f"\n{period} Period:")
        print(f"  Strategy Annual Return: {stats['Strategy Annual Return']:.2%}")
        print(f"  Market Annual Return: {stats['Market Annual Return']:.2%}")
        print(f"  Excess Return: {stats['Excess Return']:.2%}")
        print(f"  Period Length: {stats['Years']:.1f} years")

    # Print summary statistics
    print(f"\nSUMMARY STATISTICS:")
    print(f"Data points: {len(df)}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")

    if "market_ratio_scaled" in df.columns:
        print(f"Average market allocation: {df['market_ratio_scaled'].mean():.1%}")
        print(
            f"Average risk-free allocation: {df['risk_free_ratio_scaled'].mean():.1%}"
        )

    # Final values
    if "cumulative_return_strategy_crsp_log" in df.columns:
        final_strategy = df["cumulative_return_strategy_crsp_log"].iloc[-1]
        final_market = df["cumulative_return_market_crsp_log"].iloc[-1]
        print(f"Final strategy value (\\$1 invested): \\${final_strategy:.2f}")
        print(f"Final market value (\\$1 invested): \\${final_market:.2f}")
