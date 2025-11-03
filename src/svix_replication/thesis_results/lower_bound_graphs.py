from __future__ import annotations
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, pearsonr, spearmanr, skew, kurtosis

# LaTeX rendering setup
plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Computer Modern Roman"]
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10

DEFAULT_CSV_PATH_OWN = Path("data/results/20250802_162645_new_debug_full_time.csv")
DEFAULT_CSV_PATH_MARTIN = Path("data/source/lower_bound_martin.csv")


def siunitx_formatter(x, pos):
    """Format numbers with periods as thousand separators."""
    if x >= 1000:
        return f"{x:,.0f}".replace(",", ".")
    else:
        return f"{x:.0f}"


def load_data(csv_path_own: Path, csv_path_martin: Path) -> pd.DataFrame:
    df_own = pd.read_csv(csv_path_own, parse_dates=["date"])

    # Read Martin data
    df_paper = pd.read_csv(
        csv_path_martin,
        sep=";",
        header=None,
        names=["date", "30", "60", "90", "180", "360"],
        dtype=str,
    )

    # Clean asterisks and convert
    for col in ["30", "60", "90", "180", "360"]:
        df_paper[col] = (
            df_paper[col].str.replace("*", "").str.replace(",", ".").astype(float)
        )

    df_paper["date"] = pd.to_datetime(df_paper["date"], format="%Y-%m-%d")
    df_paper_long = df_paper.melt(
        id_vars=["date"],
        value_vars=["30", "60", "90", "180", "360"],
        var_name="term",
        value_name="lower_bound_martin",
    )
    df_paper_long["lower_bound_martin"] = df_paper_long["lower_bound_martin"] * 100
    df_paper_long["term"] = df_paper_long["term"].astype(int)
    df_paper_long = df_paper_long.sort_values(["date", "term"]).reset_index(drop=True)

    return pd.merge(df_own, df_paper_long, on=["date", "term"], how="left")


def save_term_plots_diff(
    df: pd.DataFrame, out_dir: str = "data/graphs", break_date="2012-01-31"
):
    """Plot lower_bound vs date with axis break and difference plot."""
    os.makedirs(out_dir, exist_ok=True)

    # Step size specifications
    major_steps_dict = {30: 2, 60: 4, 90: 3, 180: 3, 360: 4}
    minor_steps_dict = {30: 1, 60: 2, 90: 1.5, 180: 1.5, 360: 2}
    y_major_steps_dict = {30: 20, 60: 20, 90: 20, 180: 10, 360: 10}
    y_minor_steps_dict = {30: 5, 60: 5, 90: 5, 180: 2.5, 360: 2.5}

    for term, sub in df.groupby("term"):
        sub = sub.sort_values("date")
        break_date = pd.to_datetime(break_date)

        # Split data
        replication_data = sub[sub["date"] <= break_date].copy()
        extension_data = sub[sub["date"] > break_date].copy()

        # Calculate proportions
        replication_days = (
            replication_data["date"].max() - replication_data["date"].min()
        ).days
        extension_days = (
            extension_data["date"].max() - extension_data["date"].min()
        ).days
        total_days = replication_days + extension_days
        replication_ratio = replication_days / total_days
        extension_ratio = extension_days / total_days

        # Create figure
        fig = plt.figure(figsize=(12, 3))
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[replication_ratio, extension_ratio],
            height_ratios=[6, 1.25],
            hspace=0.175,
            wspace=0.015,
        )

        ax1 = fig.add_subplot(gs[0, 0])  # Top left
        ax2 = fig.add_subplot(gs[0, 1])  # Top right
        ax_diff = fig.add_subplot(gs[1, 0])  # Bottom left

        # Plot main data
        ax1.plot(
            replication_data["date"],
            replication_data["lower_bound"],
            color="black",
            linewidth=0.4,
            solid_capstyle="round",
            zorder=2,
        )
        ax1.plot(
            replication_data["date"],
            replication_data["lower_bound_martin"],
            color="cornflowerblue",
            linewidth=1.2,
            solid_capstyle="round",
            zorder=1,
        )
        ax2.plot(
            extension_data["date"],
            extension_data["lower_bound"],
            color="black",
            linewidth=0.4,
            solid_capstyle="round",
            zorder=2,
        )

        # Plot difference
        replication_data["difference"] = (
            replication_data["lower_bound"] - replication_data["lower_bound_martin"]
        )
        ax_diff.plot(
            replication_data["date"],
            replication_data["difference"],
            color="crimson",
            linewidth=0.8,
            solid_capstyle="round",
            zorder=2,
        )
        ax_diff.axhline(0, color="grey", linewidth=0.3, alpha=0.7, zorder=0)

        # Set limits and ticks
        left_margin = pd.Timedelta(days=100)
        right_margin = pd.Timedelta(days=0)

        ax1.set_xlim(
            replication_data["date"].min() - left_margin,
            replication_data["date"].max() + right_margin,
        )
        ax2.set_xlim(
            extension_data["date"].min(),
            extension_data["date"].max() + pd.Timedelta(days=100),
        )
        ax_diff.set_xlim(
            replication_data["date"].min() - left_margin,
            replication_data["date"].max() + right_margin,
        )

        # Y-axis limits
        y_max = sub["lower_bound"].max() * 1.075
        y_min = 0

        # Configure ticks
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
        ax_diff.set_xticks(
            [pd.to_datetime(f"{year}-01-01") for year in range(1996, 2013)]
        )
        ax_diff.set_xticklabels([""] * 17)

        # Y-axis ticks
        y_major_steps = y_major_steps_dict.get(term, 10)
        y_minor_steps = y_minor_steps_dict.get(term, 5)

        y_major_ticks = [
            i * y_major_steps
            for i in range(
                math.floor(y_min / y_major_steps), math.ceil(y_max / y_major_steps) + 1
            )
        ]
        y_minor_ticks = [
            i * y_minor_steps
            for i in range(
                math.floor(y_min / y_minor_steps), math.ceil(y_max / y_minor_steps) + 1
            )
            if i not in y_major_ticks
        ]

        ax1.set_yticks(y_major_ticks)
        ax1.set_yticks(y_minor_ticks, minor=True)
        ax2.set_yticks(y_major_ticks)
        ax2.set_yticks(y_minor_ticks, minor=True)
        ax2.set_yticklabels([])
        ax1.set_ylim(y_min, y_max)
        ax2.set_ylim(y_min, y_max)

        # Configure difference plot
        actual_max = replication_data["difference"].max()
        actual_min = replication_data["difference"].min()
        data_range = actual_max - actual_min

        if data_range > 0:
            required_total_range = data_range / 0.8
            margin_per_side = (required_total_range - data_range) / 2
            diff_max = actual_max + margin_per_side
            diff_min = actual_min - margin_per_side
        else:
            center = actual_max
            margin = max(1.0, abs(center) * 0.1)
            diff_max = center + margin
            diff_min = center - margin

        major_steps = major_steps_dict.get(term, 2)
        minor_steps = minor_steps_dict.get(term, 1)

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

        # Style axes
        style_axis_ticks(ax1, ax2, ax_diff)

        # Add vertical lines
        labeled_years_ax1 = [
            pd.to_datetime("2000-01-01"),
            pd.to_datetime("2005-01-01"),
            pd.to_datetime("2010-01-01"),
        ]
        labeled_years_ax2 = [pd.to_datetime("2015-01-01"), pd.to_datetime("2020-01-01")]

        for year_date in labeled_years_ax1:
            ax1.axvline(
                year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
            )
            ax_diff.axvline(
                year_date, color="lightgrey", linewidth=0.5, alpha=0.7, zorder=1
            )

        for year_date in labeled_years_ax2:
            ax2.axvline(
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

        ax1.spines["right"].set_color("black")
        ax1.spines["right"].set_linewidth(0.6)
        ax2.spines["left"].set_color("black")
        ax2.spines["left"].set_linewidth(0.6)

        # Apply formatting
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))
        ax_diff.yaxis.set_major_formatter(ticker.FuncFormatter(siunitx_formatter))

        plt.tight_layout()

        fname = Path(out_dir) / f"lower_bound_term_{int(term)}.png"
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
    """Apply tick styling to axes."""
    # Configure tick parameters for all axes
    for ax, left, right in [(ax1, True, False), (ax2, False, True)]:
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
            axis="y",
            which="major",
            length=major_length,
            width=major_width,
            color="black",
            direction="in",
            left=left,
            right=right,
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
        ax.tick_params(
            axis="y",
            which="minor",
            length=minor_length,
            width=minor_width,
            color="black",
            direction="in",
            left=left,
            right=right,
        )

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


def analyze_lower_bound_distributions_by_term(
    df: pd.DataFrame, out_dir: str = "data/graphs", break_date="2012-01-31"
) -> dict:
    """Perform distribution analysis for each term during replication period."""
    os.makedirs(out_dir, exist_ok=True)
    break_date = pd.to_datetime(break_date)
    results = {}

    for term in sorted(df["term"].unique()):
        term_data = df[df["term"] == term].copy()
        replication_data = term_data[term_data["date"] <= break_date].copy()
        df_clean = replication_data.dropna(subset=["lower_bound", "lower_bound_martin"])

        if len(df_clean) < 10:
            print(f"Term {term}: Only {len(df_clean)} observations, skipping")
            continue

        # Statistical tests
        ks_statistic, ks_p_value = ks_2samp(
            df_clean["lower_bound"], df_clean["lower_bound_martin"]
        )
        pearson_corr, pearson_p = pearsonr(
            df_clean["lower_bound"], df_clean["lower_bound_martin"]
        )
        spearman_corr, spearman_p = spearmanr(
            df_clean["lower_bound"], df_clean["lower_bound_martin"]
        )
        differences = df_clean["lower_bound"] - df_clean["lower_bound_martin"]

        stats = {
            "term": term,
            "n_observations": len(df_clean),
            "ks_statistic": ks_statistic,
            "ks_p_value": ks_p_value,
            "ks_significant": ks_p_value <= 0.05,
            "pearson_corr": pearson_corr,
            "pearson_p": pearson_p,
            "spearman_corr": spearman_corr,
            "spearman_p": spearman_p,
            "r_squared": pearson_corr**2,
            "own_mean": df_clean["lower_bound"].mean(),
            "own_std": df_clean["lower_bound"].std(),
            "martin_mean": df_clean["lower_bound_martin"].mean(),
            "martin_std": df_clean["lower_bound_martin"].std(),
            "diff_mean": differences.mean(),
            "diff_std": differences.std(),
            "mean_absolute_error": np.abs(differences).mean(),
            "root_mean_squared_error": np.sqrt((differences**2).mean()),
        }

        results[term] = stats

        # Print results
        print(f"\nTerm {term} Days:")
        print(f"Data points: {stats['n_observations']}")
        print(f"KS test: {stats['ks_statistic']:.4f} (p={stats['ks_p_value']:.4f})")

        if stats["ks_p_value"] > 0.05:
            print("Distributions are statistically similar")
        else:
            print("Distributions differ significantly")

        print(f"Correlation: {stats['pearson_corr']:.4f} (R²={stats['r_squared']:.4f})")
        print(
            f"MAE: {stats['mean_absolute_error']:.3f}, RMSE: {stats['root_mean_squared_error']:.3f}"
        )

        create_lower_bound_distribution_plot(df_clean, term, stats, out_dir)

    return results


def create_lower_bound_distribution_plot(
    df_clean: pd.DataFrame, term: int, stats: dict, out_dir: str
):
    """Create distribution comparison plot for a specific term."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

    # Histograms
    bins = np.linspace(
        min(df_clean["lower_bound"].min(), df_clean["lower_bound_martin"].min()),
        max(df_clean["lower_bound"].max(), df_clean["lower_bound_martin"].max()),
        30,
    )

    ax1.hist(
        df_clean["lower_bound_martin"],
        bins=bins,
        alpha=0.7,
        label="Martin method",
        color="cornflowerblue",
        density=True,
        edgecolor="black",
        linewidth=0.5,
    )
    ax1.hist(
        df_clean["lower_bound"],
        bins=bins,
        alpha=0.7,
        label="Own method",
        color="black",
        density=True,
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.set_xlabel("Lower Bound Value")
    ax1.set_ylabel("Density")
    ax1.set_title(f"{term}-Day Term: Distribution Comparison")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Q-Q plot
    sorted_own = np.sort(df_clean["lower_bound"])
    sorted_martin = np.sort(df_clean["lower_bound_martin"])
    quantiles = np.linspace(0, 1, min(len(sorted_own), len(sorted_martin)))
    own_quantiles = np.interp(quantiles, np.linspace(0, 1, len(sorted_own)), sorted_own)
    martin_quantiles = np.interp(
        quantiles, np.linspace(0, 1, len(sorted_martin)), sorted_martin
    )

    ax2.scatter(martin_quantiles, own_quantiles, alpha=0.6, s=1, color="black")
    min_val = min(martin_quantiles.min(), own_quantiles.min())
    max_val = max(martin_quantiles.max(), own_quantiles.max())
    ax2.plot(
        [min_val, max_val],
        [min_val, max_val],
        "r--",
        linewidth=2,
        label="Perfect match",
    )
    ax2.set_xlabel("Martin Method Quantiles")
    ax2.set_ylabel("Own Method Quantiles")
    ax2.set_title(f"{term}-Day Term: Q-Q Plot")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Empirical CDFs
    x_own = np.sort(df_clean["lower_bound"])
    y_own = np.arange(1, len(x_own) + 1) / len(x_own)
    x_martin = np.sort(df_clean["lower_bound_martin"])
    y_martin = np.arange(1, len(x_martin) + 1) / len(x_martin)

    ax3.plot(
        x_martin,
        y_martin,
        label="Martin Method CDF",
        color="cornflowerblue",
        linewidth=2,
    )
    ax3.plot(
        x_own, y_own, label="Own Method CDF", color="black", linewidth=2, linestyle="--"
    )
    ax3.set_xlabel("Lower Bound Value")
    ax3.set_ylabel("Cumulative Probability")
    ax3.set_title(
        f'{term}-Day Term: CDFs\nKS: {stats["ks_statistic"]:.4f}, p: {stats["ks_p_value"]:.4f}'
    )
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Time series of differences
    differences = df_clean["lower_bound"] - df_clean["lower_bound_martin"]
    ax4.plot(df_clean["date"], differences, color="crimson", linewidth=0.8, alpha=0.8)
    ax4.axhline(0, color="grey", linewidth=1, alpha=0.7)
    ax4.set_xlabel("Date")
    ax4.set_ylabel("Difference (Own - Martin)")
    ax4.set_title(
        f'{term}-Day Term: Differences\nMean: {stats["diff_mean"]:.3f}, Std: {stats["diff_std"]:.3f}'
    )
    ax4.grid(True, alpha=0.3)
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    fname = Path(out_dir) / f"distribution_analysis_term_{term}.png"
    fig.savefig(fname, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {fname}")


def save_distribution_summary_table(results: dict, out_dir: str = "data/graphs"):
    """Save summary table of distribution analysis results."""
    summary_data = []
    for term, stats in results.items():
        summary_data.append(
            {
                "Term (Days)": term,
                "N Obs": stats["n_observations"],
                "KS Statistic": f"{stats['ks_statistic']:.4f}",
                "KS p-value": f"{stats['ks_p_value']:.4f}",
                "Pearson r": f"{stats['pearson_corr']:.4f}",
                "R²": f"{stats['r_squared']:.4f}",
                "MAE": f"{stats['mean_absolute_error']:.3f}",
                "RMSE": f"{stats['root_mean_squared_error']:.3f}",
                "Mean Diff": f"{stats['diff_mean']:.3f}",
            }
        )

    summary_df = pd.DataFrame(summary_data)
    csv_path = Path(out_dir) / "distribution_analysis_summary.csv"
    summary_df.to_csv(csv_path, index=False)

    print(f"\nDistribution Analysis Summary:")
    print(summary_df.to_string(index=False))
    print(f"Saved: {csv_path}")

    return summary_df


if __name__ == "__main__":
    df = load_data(DEFAULT_CSV_PATH_OWN, DEFAULT_CSV_PATH_MARTIN)
    distribution_results = analyze_lower_bound_distributions_by_term(df)
    summary_df = save_distribution_summary_table(distribution_results)
    save_term_plots_diff(df)
