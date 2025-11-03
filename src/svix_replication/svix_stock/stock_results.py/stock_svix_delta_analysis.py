from __future__ import annotations
import os
import math
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import numpy as np
import pyreadr
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
from scipy import stats
import matplotlib.ticker as ticker


# Use LaTeX rendering
plt.rcParams["text.usetex"] = True
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Computer Modern Roman"]
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 10
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10

DEFAULT_PICKLE_PATH_OWN_STOCK_SVIX = Path(
    "data/cache/final_variance_indices_1996_2023.pkl"
)
DEFAULT_RDATA_PATH_MARTIN = Path("data/source/SVIX_replication_data.Rdata")


def load_data(path_own: Path, path_martin: Path) -> pd.DataFrame:
    """Load and merge variance indices with Martin paper data"""

    # Load variance indices
    variance_indices = pd.read_pickle(path_own)

    # Load Martin paper data
    result_paper = pyreadr.read_r(path_martin)

    # Use 30-day variance indices
    variance_30d = variance_indices[variance_indices["term"] == 30].copy()

    # Get Martin paper data
    martin_daily = result_paper["data.daily"].copy()
    martin_daily["date"] = pd.to_datetime(martin_daily["date"])

    # Merge
    comparison_data = variance_30d.merge(
        martin_daily[["date", "basket.svix2"]], on="date", how="inner"
    )

    your_svix_col = "variance_index_compustat"
    paper_svix_col = "basket.svix2"

    # Calculate absolute delta
    print(f"Step 2: Calculating absolute delta...")
    print(f"Using your column: {your_svix_col}")
    print(f"Using paper column: {paper_svix_col}")

    # Filter for valid data
    valid_data = comparison_data.dropna(subset=[your_svix_col, paper_svix_col]).copy()
    valid_data[your_svix_col] *= 100
    valid_data[paper_svix_col] *= 100
    valid_data["absolute_delta"] = np.abs(
        valid_data[your_svix_col] - valid_data[paper_svix_col]
    )
    valid_data["date"] = pd.to_datetime(valid_data["date"])

    print(f"Valid observations for analysis: {len(valid_data):,}")
    print(
        f"Date range: {valid_data['date'].min().date()} to {valid_data['date'].max().date()}"
    )

    return valid_data, your_svix_col, paper_svix_col


def assign_time_period(date, time_periods):
    """Assign time period based on date"""
    for period_name, period_info in time_periods.items():
        start_date = pd.to_datetime(period_info["start"])
        end_date = pd.to_datetime(period_info["end"])
        if start_date <= date <= end_date:
            return period_name
    return "Other"


def perform_regression_analysis(valid_data, your_svix_col):
    """Perform linear and quadratic regression analysis"""

    X = valid_data[your_svix_col].values.reshape(-1, 1)
    y = valid_data["absolute_delta"].values

    # Fit linear model
    linear_reg = LinearRegression()
    linear_reg.fit(X, y)
    y_pred_linear = linear_reg.predict(X)
    r2_linear = r2_score(y, y_pred_linear)

    # Fit quadratic model
    poly_features = PolynomialFeatures(degree=2)
    X_poly = poly_features.fit_transform(X)
    quad_reg = LinearRegression()
    quad_reg.fit(X_poly, y)
    y_pred_quad = quad_reg.predict(X_poly)
    r2_quad = r2_score(y, y_pred_quad)

    # F-test for quadratic vs linear
    n = len(y)
    p_linear = 2  # intercept + slope
    p_quad = 3  # intercept + slope + quadratic term

    ss_res_linear = np.sum((y - y_pred_linear) ** 2)
    ss_res_quad = np.sum((y - y_pred_quad) ** 2)

    f_stat = ((ss_res_linear - ss_res_quad) / 1) / (ss_res_quad / (n - p_quad))
    f_pvalue = 1 - stats.f.cdf(f_stat, 1, n - p_quad)

    # Extract coefficients
    intercept = quad_reg.intercept_
    linear_coef = quad_reg.coef_[1]
    quad_coef = quad_reg.coef_[2]

    return {
        "linear_reg": linear_reg,
        "quad_reg": quad_reg,
        "poly_features": poly_features,
        "r2_linear": r2_linear,
        "r2_quad": r2_quad,
        "f_stat": f_stat,
        "f_pvalue": f_pvalue,
        "intercept": intercept,
        "linear_coef": linear_coef,
        "quad_coef": quad_coef,
        "X": X,
        "y": y,
    }


def print_statistical_output(
    regression_results, valid_data, your_svix_col, time_periods
):
    """Print comprehensive statistical analysis to console"""

    results = regression_results

    print("\n" + "=" * 80)
    print("QUADRATIC RELATIONSHIP TEST")
    print("=" * 80)
    print(f"Linear R²: {results['r2_linear']:.6f}")
    print(f"Quadratic R²: {results['r2_quad']:.6f}")
    print(f"R² improvement: {results['r2_quad'] - results['r2_linear']:.6f}")
    print(f"F-statistic: {results['f_stat']:.4f}")
    print(f"p-value: {results['f_pvalue']:.6f}")
    print(
        f"Quadratic term significant: {'Yes' if results['f_pvalue'] < 0.05 else 'No'}"
    )

    print(
        f"\nQuadratic model: Δ = {results['intercept']:.6f} + {results['linear_coef']:.6f}*SVIX + {results['quad_coef']:.6f}*SVIX²"
    )

    # Heteroskedasticity test
    print(f"\nHeteroskedasticity Test (Variance Ratio):")
    svix_median = valid_data[your_svix_col].median()
    low_svix = valid_data[valid_data[your_svix_col] <= svix_median]
    high_svix = valid_data[valid_data[your_svix_col] > svix_median]

    low_svix_var = low_svix["absolute_delta"].var()
    high_svix_var = high_svix["absolute_delta"].var()
    variance_ratio = high_svix_var / low_svix_var

    print(
        f"  Low SVIX group (≤ median): {len(low_svix):,} obs, variance = {low_svix_var:.8f}"
    )
    print(
        f"  High SVIX group (> median): {len(high_svix):,} obs, variance = {high_svix_var:.8f}"
    )
    print(f"  Variance ratio (High/Low): {variance_ratio:.4f}")
    print(
        f"  Interpretation: {'Strong heteroskedasticity detected' if variance_ratio > 2.0 else 'Moderate heteroskedasticity' if variance_ratio > 1.5 else 'Limited heteroskedasticity'}"
    )

    # Period-specific analysis
    print(f"\n" + "=" * 60)
    print("TIME PERIOD ANALYSIS")
    print("=" * 60)

    overall_correlation = valid_data[your_svix_col].corr(valid_data["absolute_delta"])
    print(
        f"Overall correlation (SVIX level vs Absolute Delta): {overall_correlation:.4f}"
    )

    print(f"\nPeriod-specific analysis:")
    for period_name in time_periods.keys():
        period_data = valid_data[valid_data["time_period"] == period_name]
        if len(period_data) > 5:
            corr = period_data[your_svix_col].corr(period_data["absolute_delta"])
            mean_svix = period_data[your_svix_col].mean()
            mean_delta = period_data["absolute_delta"].mean()
            std_delta = period_data["absolute_delta"].std()

            print(f"\n{period_name}:")
            print(f"  Observations: {len(period_data):,}")
            print(f"  Correlation: {corr:.4f}")
            print(f"  Mean SVIX: {mean_svix:.6f}")
            print(f"  Mean absolute delta: {mean_delta:.6f}")
            print(f"  Std of absolute delta: {std_delta:.6f}")


def add_linear_r2_box(ax, r2_lin: float):
    """Add only linear R² value"""
    ax.text(
        0.075,
        0.95,
        f"$R^2_{{lin}} = {r2_lin:.3f}$",
        transform=ax.transAxes,
        fontsize=9,
        ha="left",
        va="top",
        zorder=100,
    )


def add_quad_r2_box(ax, r2_quad: float):
    """Add only quadratic R² value"""
    ax.text(
        0.075,
        0.95,
        f"$R^2_{{quad}} = {r2_quad:.3f}$",
        transform=ax.transAxes,
        fontsize=9,
        ha="left",
        va="top",
        zorder=100,
    )


def add_period_legend(ax, time_periods: dict):
    """Add matplotlib legend with colored markers for each period"""
    handles = []
    labels = []

    for period_name, period_info in time_periods.items():
        # Create a dummy scatter plot for the legend
        handle = ax.scatter(
            [],
            [],
            color=period_info.get("color", "black"),
            marker=period_info.get("marker", "."),
            s=30,  # slightly larger for legend visibility
            alpha=1.0,  # full opacity for legend
            label=period_info.get("label", period_name),
        )
        handles.append(handle)
        labels.append(period_info.get("label", period_name))

    # Add the legend
    ax.legend(
        handles, labels, loc="upper left", fontsize=8, frameon=False, markerscale=1.0
    )


def save_svix_delta_triptych_with_quadratic(
    valid_data: pd.DataFrame,
    time_periods: dict,
    your_svix_col: str,
    out_path: str = "data/graphs/svix_delta_triptych_quadratic.png",
    global_results: dict | None = None,
):
    """
    1x3 scatter (shared y, no legend), one subplot per period:
      - global quadratic fit (dashed black) from perform_regression_analysis(valid_data, your_svix_col)
      - per-period quadratic fit (solid, period color)

    valid_data must contain: your_svix_col, "absolute_delta", "time_period".
    time_periods: {period_name: {"color": <color>, "marker": <marker>}, ...}
    """

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Use provided global regression or compute it once from the full data
    if global_results is None:
        global_results = perform_regression_analysis(
            valid_data.dropna(subset=[your_svix_col, "absolute_delta"]), your_svix_col
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 3),
    )  #  sharey=True, sharex=True
    axes = np.atleast_1d(axes)

    y_min_g = valid_data["absolute_delta"].min()
    y_max_g = valid_data["absolute_delta"].max()

    x_min_g = valid_data[your_svix_col].min()
    x_max_g = valid_data[your_svix_col].max()

    # constant padding so (0,0) sits the same distance from the corner in all panels
    xmax_global = valid_data[your_svix_col].max()
    ymax_global = valid_data["absolute_delta"].max()

    x_pad = 0.02 * xmax_global  # 2% of global range (adjust)
    y_pad = 0.02 * ymax_global

    x_left = -x_pad  # same left bound for all
    y_bottom = -y_pad  # same bottom bound for all

    for ax, (period_name, period_info) in zip(axes, time_periods.items()):
        sub = valid_data.loc[
            valid_data["time_period"] == period_name, [your_svix_col, "absolute_delta"]
        ].dropna()

        # Scatter
        if not sub.empty:
            ax.scatter(
                sub[your_svix_col],
                sub["absolute_delta"],
                color=period_info.get("color", None),
                marker=period_info.get("marker", "o"),
                alpha=period_info.get("alpha", None),
                s=period_info.get("s", None),
                edgecolors="none",
                rasterized=True,
            )

            # # --- Sub-plot linear regression ---
            # X_sub = sub[[your_svix_col]].values
            # y_sub = sub["absolute_delta"].values
            # if len(sub) >= 2:
            #     lin = LinearRegression().fit(X_sub, y_sub)
            #     x_line = np.linspace(X_sub.min(), X_sub.max(), 150).reshape(-1, 1)
            #     y_line = lin.predict(x_line)
            #     ax.plot(
            #         x_line,
            #         y_line,
            #         linewidth=0.6,  # very thin
            #         alpha=0.4,  # de-emphasized
            #         linestyle="-",  # simple line
            #         color=period_info.get("color", None),  # same hue as points
            #         zorder=1,  # draw behind points
            #     )

            # --- Global linear regression  ---
            x_line_global = np.linspace(
                sub[your_svix_col].min(), sub[your_svix_col].max(), 150
            ).reshape(-1, 1)
            y_line_global = global_results["linear_reg"].predict(x_line_global)

            ax.plot(
                x_line_global,
                y_line_global,
                color="black",
                linestyle=":",
                linewidth=0.8,
                alpha=0.4,  # make it subtle
                zorder=1,
            )

            # Griline for the regression
            x_min_sub, x_max_sub = sub[your_svix_col].min(), sub[your_svix_col].max()
            if (
                np.isfinite(x_min_sub)
                and np.isfinite(x_max_sub)
                and x_max_sub > x_min_sub
            ):
                x_grid = np.linspace(x_min_sub, x_max_sub, 200).reshape(-1, 1)

                # # --- quadratic sub-period regression ---
                # if len(sub) >= 3:
                #     res_local = perform_regression_analysis(sub, your_svix_col)
                #     y_local = res_local["quad_reg"].predict(
                #         res_local["poly_features"].transform(x_grid)
                #     )
                #     ax.plot(
                #         x_grid,
                #         y_local,
                #         color=period_info.get("color", "C0"),
                #         linewidth=1.0,
                #     )

                # --- quadratic global regression ---
                y_global = global_results["quad_reg"].predict(
                    global_results["poly_features"].transform(x_grid)
                )
                ax.plot(
                    x_grid,
                    y_global,
                    color="black",
                    linestyle="--",
                    linewidth=0.8,
                    alpha=0.6,
                )

        ax.axhline(0, color="grey", linewidth=0.3, alpha=0.7, zorder=0)
        ax.axvline(0, color="grey", linewidth=0.3, alpha=0.7, zorder=0)

        ax.set_title(period_name)

        # Style main lower axes
        ax.tick_params(
            axis="x",
            which="major",
            length=4,
            width=1,
            color="black",
            direction="in",
        )

        ax.tick_params(
            axis="y",
            which="major",
            length=4,
            width=1,
            color="black",
            direction="in",
        )

        p = 0.075

        xmax = sub[your_svix_col].max()
        ymax = sub["absolute_delta"].max()

        xmin = -(p / (1.0 - p)) * xmax
        ymin = -(p / (1.0 - p)) * ymax

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.margins(x=0, y=0)  # no extra auto-padding

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_svix_showcase_triptych(
    valid_data: pd.DataFrame,
    time_periods: dict,
    your_svix_col: str,
    global_results: dict,
    out_path: str = "data/graphs/svix_showcase_triptych.png",
    pad_frac: float = 0.02,  # 2% inward offset for origin
    zoom_frac: float = 0.50,  # 50% close-up for panel 3
):
    """
    3 panels using ALL data (colored by time_period):
      [0] global linear fit
      [1] global quadratic fit (+ faint linear)
      [2] same as [1], but zoomed to zoom_frac of global max (x & y)
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # Precompute globals
    df = valid_data.dropna(
        subset=[your_svix_col, "absolute_delta", "time_period"]
    ).copy()
    x_all = df[your_svix_col].to_numpy()
    y_all = df["absolute_delta"].to_numpy()

    r2_linear = global_results["r2_linear"]
    r2_quad = global_results["r2_quad"]

    x_max = float(np.nanmax(x_all))
    y_max = float(np.nanmax(y_all))

    # origin padding so (0,0) sits a fixed fraction from the corner
    x_min = -(pad_frac / (1.0 - pad_frac)) * x_max
    y_min = -(pad_frac / (1.0 - pad_frac)) * y_max

    # global x-grid for model lines
    x_grid = np.linspace(0.0, x_max, 300).reshape(-1, 1)
    y_lin = global_results["linear_reg"].predict(x_grid)
    y_quad = global_results["quad_reg"].predict(
        global_results["poly_features"].transform(x_grid)
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax in axes:
        # scatter: all data, colored by period (small, rasterized)
        for period_name, period_info in time_periods.items():
            sub = df[df["time_period"] == period_name]
            if len(sub):
                ax.scatter(
                    sub[your_svix_col],
                    sub["absolute_delta"],
                    s=6,
                    alpha=1,
                    color=period_info.get("color", None),
                    marker=period_info.get("marker", "."),
                    edgecolors="none",
                    zorder=period_info.get("zorder", None),
                    rasterized=True,
                )
        # Style main lower axes
        ax.tick_params(
            axis="x",
            which="major",
            length=4,
            width=1,
            color="black",
            direction="in",
        )

        ax.tick_params(
            axis="y",
            which="major",
            length=4,
            width=1,
            color="black",
            direction="in",
        )

        ax.axhline(0, color="grey", lw=0.4, alpha=0.6, zorder=0)
        ax.axvline(0, color="grey", lw=0.4, alpha=0.6, zorder=0)

    axes[0].set_title("Linear Fit")
    axes[1].set_title("Quadratic Fit")
    axes[2].set_title(f"Close-up")

    # Panel 1: linear only
    axes[0].plot(
        x_grid,
        y_lin,
        color="black",
        linestyle=":",
        linewidth=0.8,
        alpha=1,
        zorder=10,
    )
    axes[0].plot(
        x_grid,
        y_quad,
        color="darkslategrey",
        linestyle="--",
        linewidth=0.8,
        alpha=0.2,
    )

    # Panel 2: quadratic + faint linear
    axes[1].plot(
        x_grid,
        y_quad,
        color="darkslategrey",
        linestyle="--",
        linewidth=0.8,
        alpha=1,
        zorder=10,
    )
    axes[1].plot(x_grid, y_lin, color="black", linestyle=":", linewidth=0.8, alpha=0.2)

    # Panel 3: same lines, but zoomed
    axes[2].plot(
        x_grid,
        y_quad,
        color="darkslategrey",
        linestyle="--",
        linewidth=0.8,
        alpha=0.75,
        zorder=10,
    )
    axes[2].plot(
        x_grid,
        y_lin,
        color="black",
        linestyle=":",
        linewidth=0.8,
        alpha=0.75,
        zorder=10,
    )

    real_x_max = x_max * 1.05

    # Limits: panels 0–1 full-scale with fixed origin padding
    for ax in (axes[0], axes[1]):
        ax.xaxis.set_major_locator(ticker.MultipleLocator(50))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(50))
        ax.set_xlim(x_min, real_x_max)
        ax.set_ylim(y_min, 250)
        ax.margins(x=0, y=0)

    # R² labels (same position and style on every subplot)
    r2_lin_global = global_results["r2_linear"]
    r2_quad_global = global_results["r2_quad"]

    # R² labels - add to ALL panels
    r2_lin_global = global_results["r2_linear"]
    r2_quad_global = global_results["r2_quad"]

    # Add R² box to all three panels
    add_linear_r2_box(axes[0], r2_lin_global)
    add_quad_r2_box(axes[1], r2_quad_global)
    add_period_legend(axes[2], time_periods)

    # Panel 3: close-up to zoom_frac of global max, with the SAME padding rule
    x_max_zoom = x_max * zoom_frac
    y_max_zoom = y_max * zoom_frac
    x_min_zoom = -(pad_frac / (1.0 - pad_frac)) * x_max_zoom
    y_min_zoom = -(pad_frac / (1.0 - pad_frac)) * y_max_zoom
    axes[2].set_xlim(x_min_zoom, x_max_zoom)
    axes[2].set_ylim(y_min_zoom, y_max_zoom)
    axes[2].margins(x=0, y=0)

    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    """Main function to run the heteroskedasticity analysis"""

    time_periods = {
        "1996--2004": {
            "start": "1996-01-01",
            "end": "2004-12-31",
            "color": "cornflowerblue",  # moved to background
            "marker": ".",
            "alpha": 0.2,  # very faint
            "s": 12,  # very small
            "zorder": 1,  # bottom layer
        },
        "2004--2010": {
            "start": "2005-01-01",
            "end": "2009-12-31",
            "color": "black",  # middle layer
            "marker": ".",
            "alpha": 0.5,  # medium
            "s": 12,  # medium
            "zorder": 2,  # middle layer
        },
        "2010-2014": {
            "start": "2010-01-01",
            "end": "2014-12-31",
            "color": "teal",  # stays prominent on top
            "marker": ".",
            "alpha": 0.05,  # fully opaque
            "s": 12,  # noticeably larger
            "zorder": 3,  # top layer
            "label": "2010--2014",
        },
    }

    print("=" * 80)
    print("SVIX HETEROSKEDASTICITY ANALYSIS")
    print("Analyzing quadratic relationship between SVIX levels and absolute delta")
    print("=" * 80)

    # Load data
    valid_data, your_svix_col, paper_svix_col = load_data(
        DEFAULT_PICKLE_PATH_OWN_STOCK_SVIX, DEFAULT_RDATA_PATH_MARTIN
    )

    # Assign time periods
    valid_data["time_period"] = valid_data["date"].apply(
        lambda x: assign_time_period(x, time_periods)
    )

    # Print period statistics
    print("\nObservations by time period:")
    period_counts = valid_data["time_period"].value_counts()
    for period, count in period_counts.items():
        if period != "Other":
            period_data = valid_data[valid_data["time_period"] == period]
            print(f"{period}: {count:,} observations")
            print(
                f"  Date range: {period_data['date'].min().date()} to {period_data['date'].max().date()}"
            )
            print(
                f"  SVIX range: {period_data[your_svix_col].min():.6f} to {period_data[your_svix_col].max():.6f}"
            )
            print(
                f"  Delta range: {period_data['absolute_delta'].min():.6f} to {period_data['absolute_delta'].max():.6f}"
            )

    # Perform regression analysis
    regression_results = perform_regression_analysis(valid_data, your_svix_col)

    # Print statistical output
    print_statistical_output(
        regression_results, valid_data, your_svix_col, time_periods
    )

    save_svix_showcase_triptych(
        valid_data,
        time_periods,
        your_svix_col=your_svix_col,
        global_results=regression_results,
        out_path="data/graphs/svix_showcase_triptych.png",
        pad_frac=0.05,
        zoom_frac=0.15,
    )

    save_svix_delta_triptych_with_quadratic(
        valid_data,
        time_periods,
        your_svix_col="variance_index_compustat",
        global_results=regression_results,
    )


if __name__ == "__main__":
    main()
