import pandas as pd
import numpy as np


class AverageStockVarianceCalculator:

    def __init__(self):
        pass

    def run_complete_analysis(
        self,
        individual_results: pd.DataFrame,
        filter_type: str = "lenient",
        apply_theoretical_filter: bool = True,
        return_all_steps: bool = False,
    ) -> dict:
        """Complete analysis pipeline with minimal output."""

        results = {}

        # Step 1: Filter data
        filtered_data = self.apply_data_quality_filters(individual_results, filter_type)
        results["filtered_data"] = filtered_data

        # Step 2: Compare data sources
        comparison_stats = self.compare_data_sources(filtered_data)
        results["data_comparison"] = comparison_stats

        # Step 3: Calculate variance indices
        variance_indices = self.calculate_variance_indices(filtered_data)
        results["variance_indices"] = variance_indices

        # Step 4: Check consistency
        if apply_theoretical_filter and len(variance_indices) > 0:
            consistency_results = self.apply_theoretical_consistency_filter(
                variance_indices
            )
            results["theoretical_consistency"] = consistency_results

        # Print concise summary
        self._print_concise_summary(individual_results, filtered_data, variance_indices)

        return (
            results
            if return_all_steps
            else {
                "variance_indices": variance_indices,
                "retention_rate": len(filtered_data) / len(individual_results) * 100,
            }
        )

    def calculate_variance_indices(
        self, individual_results: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate variance indices (weighted average SVIX) using both CRSP and Compustat weights.

        Args:
            individual_results: DataFrame with individual stock SVIX results and weights

        Returns:
            DataFrame: Variance indices for each date/term combination
        """
        # First ensure weights are calculated
        df_with_weights = self.calculate_weights_both_sources(individual_results)

        variance_results = []

        # Get unique date/term combinations
        date_term_combinations = df_with_weights[["date", "term"]].drop_duplicates()

        print(
            f"Calculating variance indices for {len(date_term_combinations)} date/term combinations..."
        )

        for _, row in date_term_combinations.iterrows():
            date = row["date"]
            term = row["term"]

            # Filter for this specific date and term
            day_term_data = df_with_weights[
                (df_with_weights["date"] == date) & (df_with_weights["term"] == term)
            ].copy()

            if len(day_term_data) == 0:
                continue

            # Remove stocks with missing SVIX
            valid_data = day_term_data.dropna(subset=["svix"]).copy()

            if len(valid_data) == 0:
                continue

            # Calculate CRSP-weighted variance index
            crsp_valid = valid_data.dropna(subset=["weight_crsp"])
            if len(crsp_valid) > 0 and crsp_valid["weight_crsp"].sum() > 0:
                # Renormalize weights to sum to 1
                crsp_valid = crsp_valid.copy()
                crsp_valid["weight_crsp_norm"] = (
                    crsp_valid["weight_crsp"] / crsp_valid["weight_crsp"].sum()
                )
                variance_index_crsp = (
                    crsp_valid["svix"] * crsp_valid["weight_crsp_norm"]
                ).sum()
            else:
                variance_index_crsp = np.nan

            # Calculate Compustat-weighted variance index
            comp_valid = valid_data.dropna(subset=["weight_compustat"])
            if len(comp_valid) > 0 and comp_valid["weight_compustat"].sum() > 0:
                # Renormalize weights to sum to 1
                comp_valid = comp_valid.copy()
                comp_valid["weight_comp_norm"] = (
                    comp_valid["weight_compustat"]
                    / comp_valid["weight_compustat"].sum()
                )
                variance_index_compustat = (
                    comp_valid["svix"] * comp_valid["weight_comp_norm"]
                ).sum()
            else:
                variance_index_compustat = np.nan

            # Calculate Hybrid-weighted variance index (after the Compustat section)
            if "weight_hybrid" in valid_data.columns:
                hybrid_valid = valid_data.dropna(subset=["weight_hybrid"])
                if len(hybrid_valid) > 0 and hybrid_valid["weight_hybrid"].sum() > 0:
                    # Renormalize weights to sum to 1
                    hybrid_valid = hybrid_valid.copy()
                    hybrid_valid["weight_hybrid_norm"] = (
                        hybrid_valid["weight_hybrid"]
                        / hybrid_valid["weight_hybrid"].sum()
                    )
                    variance_index_hybrid = (
                        hybrid_valid["svix"] * hybrid_valid["weight_hybrid_norm"]
                    ).sum()
                else:
                    variance_index_hybrid = np.nan
            else:
                variance_index_hybrid = np.nan

            # Calculate equal-weighted variance index as benchmark
            variance_index_equal = valid_data["svix"].mean()

            # Collect statistics
            result = {
                "date": date,
                "term": term,
                "variance_index_crsp": variance_index_crsp,
                "variance_index_compustat": variance_index_compustat,
                "variance_index_hybrid": variance_index_hybrid,
                "variance_index_equal": variance_index_equal,
                "n_stocks_total": len(valid_data),
                "n_stocks_crsp": len(crsp_valid) if len(crsp_valid) > 0 else 0,
                "n_stocks_compustat": len(comp_valid) if len(comp_valid) > 0 else 0,
                "total_market_cap_crsp": (
                    valid_data["total_market_cap_crsp"].iloc[0]
                    if len(valid_data) > 0
                    else np.nan
                ),
                "total_market_cap_compustat": (
                    valid_data["total_market_cap_compustat"].iloc[0]
                    if len(valid_data) > 0
                    else np.nan
                ),
                "individual_svix_stats": {
                    "min": valid_data["svix"].min(),
                    "max": valid_data["svix"].max(),
                    "mean": valid_data["svix"].mean(),
                    "median": valid_data["svix"].median(),
                    "std": valid_data["svix"].std(),
                },
            }

            variance_results.append(result)

        variance_df = pd.DataFrame(variance_results)

        # Summary statistics
        if len(variance_df) > 0:
            valid_crsp = variance_df.dropna(subset=["variance_index_crsp"])
            valid_comp = variance_df.dropna(subset=["variance_index_compustat"])
            valid_hybrid = variance_df.dropna(subset=["variance_index_hybrid"])

            print(
                f"✓ Calculated variance indices for {len(variance_df)} date/term combinations"
            )
            print(f"  CRSP-weighted: {len(valid_crsp)} valid calculations")
            print(f"  Compustat-weighted: {len(valid_comp)} valid calculations")
            print(f"  Hybrid-weighted: {len(valid_hybrid)} valid calculations")

            if len(valid_crsp) > 0:
                print(
                    f"  CRSP variance index range: {valid_crsp['variance_index_crsp'].min():.4f} - {valid_crsp['variance_index_crsp'].max():.4f}"
                )

            if len(valid_comp) > 0:
                print(
                    f"  Compustat variance index range: {valid_comp['variance_index_compustat'].min():.4f} - {valid_comp['variance_index_compustat'].max():.4f}"
                )

            if len(valid_hybrid) > 0:
                print(
                    f"  Hybrid variance index range: {valid_hybrid['variance_index_hybrid'].min():.4f} - {valid_hybrid['variance_index_hybrid'].max():.4f}"
                )

        return variance_df

    def calculate_weights_both_sources(
        self, individual_results: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate index weights using both CRSP and Compustat market caps.
        Falls back to monthly Compustat data when daily data is unavailable.

        Args:
            individual_results: DataFrame with individual stock results

        Returns:
            DataFrame: Input data with added weight columns
        """
        df = individual_results.copy()

        # Calculate market caps if not already present
        if "market_cap_crsp_calc" not in df.columns:
            df["market_cap_crsp_calc"] = (
                df["price_close_crsp"].abs() * df["shares_outstanding_crsp"]
            )

        if "market_cap_comp_calc" not in df.columns:
            # Start with daily Compustat data
            df["market_cap_comp_calc"] = (
                df["price_close_compustat"].abs() * df["shares_outstanding_compustat"]
            )

            # For missing daily market caps, try different combinations
            missing_daily = df["market_cap_comp_calc"].isna()

            if missing_daily.any():
                # Option 1: Use monthly Compustat market cap
                if "market_cap_compustat_monthly" in df.columns:
                    df.loc[missing_daily, "market_cap_comp_calc"] = df.loc[
                        missing_daily, "market_cap_compustat_monthly"
                    ]

                # Create hybrid: CRSP daily price × Compustat monthly shares
                df["market_cap_hybrid"] = (
                    df["price_close_crsp"].abs()
                    * df["shares_outstanding_compustat_monthly"]
                )

        # Calculate weights by date (group by date to get total market cap each day)
        def calc_weights(group):
            group = group.copy()

            # CRSP weights
            crsp_total = group["market_cap_crsp_calc"].sum()
            if crsp_total > 0:
                group["weight_crsp"] = group["market_cap_crsp_calc"] / crsp_total
            else:
                group["weight_crsp"] = np.nan

            # Compustat weights (with monthly fallback)
            comp_total = group["market_cap_comp_calc"].sum()
            if comp_total > 0:
                group["weight_compustat"] = group["market_cap_comp_calc"] / comp_total
            else:
                group["weight_compustat"] = np.nan

            # Hybrid weights (CRSP price × Compustat monthly shares)
            if "market_cap_hybrid" in group.columns:
                hybrid_total = group["market_cap_hybrid"].sum()
                if hybrid_total > 0:
                    group["weight_hybrid"] = group["market_cap_hybrid"] / hybrid_total
                else:
                    group["weight_hybrid"] = np.nan

            # Store totals for reference
            group["total_market_cap_crsp"] = crsp_total
            group["total_market_cap_compustat"] = comp_total
            if "market_cap_hybrid" in group.columns:
                group["total_market_cap_hybrid"] = hybrid_total

            return group

        # Apply weight calculation by date
        df = df.groupby("date", group_keys=False).apply(calc_weights)

        return df

    def compare_data_sources(self, individual_results: pd.DataFrame) -> dict:
        """
        Compare CRSP vs Compustat prices and shares outstanding.

        Args:
            individual_results: DataFrame with both CRSP and Compustat data

        Returns:
            dict: Comparison statistics and correlations
        """
        # Filter for rows with both data sources available
        comparison_data = individual_results.dropna(
            subset=[
                "price_close_crsp",
                "price_close_compustat",
                "shares_outstanding_crsp",
                "shares_outstanding_compustat",
            ]
        ).copy()

        if len(comparison_data) == 0:
            return {"error": "No overlapping CRSP/Compustat data available"}

        # Price comparison
        price_diff = (
            comparison_data["price_close_crsp"]
            - comparison_data["price_close_compustat"]
        )
        price_ratio = (
            comparison_data["price_close_crsp"]
            / comparison_data["price_close_compustat"]
        )

        # Shares outstanding comparison
        shares_diff = (
            comparison_data["shares_outstanding_crsp"]
            - comparison_data["shares_outstanding_compustat"]
        )
        shares_ratio = (
            comparison_data["shares_outstanding_crsp"]
            / comparison_data["shares_outstanding_compustat"]
        )

        # Market cap comparison
        comparison_data["market_cap_crsp_calc"] = (
            comparison_data["price_close_crsp"]
            * comparison_data["shares_outstanding_crsp"]
        )
        comparison_data["market_cap_comp_calc"] = (
            comparison_data["price_close_compustat"]
            * comparison_data["shares_outstanding_compustat"]
        )

        mc_diff = (
            comparison_data["market_cap_crsp_calc"]
            - comparison_data["market_cap_comp_calc"]
        )
        mc_ratio = (
            comparison_data["market_cap_crsp_calc"]
            / comparison_data["market_cap_comp_calc"]
        )

        return {
            "sample_size": len(comparison_data),
            "price_comparison": {
                "correlation": comparison_data["price_close_crsp"].corr(
                    comparison_data["price_close_compustat"]
                ),
                "mean_diff": price_diff.mean(),
                "median_diff": price_diff.median(),
                "std_diff": price_diff.std(),
                "mean_ratio": price_ratio.mean(),
                "median_ratio": price_ratio.median(),
                "pct_within_1pct": (abs(price_ratio - 1) <= 0.01).mean() * 100,
            },
            "shares_comparison": {
                "correlation": comparison_data["shares_outstanding_crsp"].corr(
                    comparison_data["shares_outstanding_compustat"]
                ),
                "mean_diff": shares_diff.mean(),
                "median_diff": shares_diff.median(),
                "std_diff": shares_diff.std(),
                "mean_ratio": shares_ratio.mean(),
                "median_ratio": shares_ratio.median(),
                "pct_within_5pct": (abs(shares_ratio - 1) <= 0.05).mean() * 100,
            },
            "market_cap_comparison": {
                "correlation": comparison_data["market_cap_crsp_calc"].corr(
                    comparison_data["market_cap_comp_calc"]
                ),
                "mean_diff": mc_diff.mean(),
                "median_diff": mc_diff.median(),
                "std_diff": mc_diff.std(),
                "mean_ratio": mc_ratio.mean(),
                "median_ratio": mc_ratio.median(),
                "pct_within_5pct": (abs(mc_ratio - 1) <= 0.05).mean() * 100,
            },
        }

    def apply_data_quality_filters(
        self, individual_results: pd.DataFrame, filter_type: str = "lenient"
    ) -> pd.DataFrame:
        df = individual_results.copy()

        # Remove zero/negative SVIX
        df_clean = df[df["svix"] > 0].copy()

        # Apply monotonicity filter
        if filter_type == "strict":
            result = self._apply_strict_monotonicity_filter(df_clean)
        elif filter_type == "lenient":
            result = self._apply_lenient_monotonicity_filter(df_clean)
        else:
            result = df_clean

        print(f"Filtered: {len(df):,} → {len(result):,} records ({filter_type} filter)")
        return result

    def _apply_strict_monotonicity_filter(self, df):
        df_sorted = df.sort_values(["date", "secid", "term"]).reset_index(drop=True)
        violations = 0
        total_groups = 0
        valid_mask = np.ones(len(df_sorted), dtype=bool)

        for (date, secid), group in df_sorted.groupby(["date", "secid"]):
            total_groups += 1
            if len(group) < 2:
                continue
            svix_values = group["svix"].values
            if not np.all(svix_values[1:] >= svix_values[:-1]):
                violations += 1
                valid_mask[group.index] = False

        print(
            f"Strict monotonicity: {violations:,}/{total_groups:,} groups removed ({violations/total_groups*100:.1f}%)"
        )
        return df_sorted[valid_mask]

    def _apply_lenient_monotonicity_filter(self, df, max_violations=1, tolerance=0.05):
        df_sorted = df.sort_values(["date", "secid", "term"]).reset_index(drop=True)
        violations_count = 0
        total_groups = 0
        valid_mask = np.ones(len(df_sorted), dtype=bool)

        for (date, secid), group in df_sorted.groupby(["date", "secid"]):
            total_groups += 1
            if len(group) < 2:
                continue
            svix_values = group["svix"].values
            violations = sum(
                1
                for i in range(1, len(svix_values))
                if (svix_values[i] - svix_values[i - 1]) / svix_values[i - 1]
                < -tolerance
            )
            if violations > max_violations:
                violations_count += 1
                valid_mask[group.index] = False

        print(
            f"Lenient monotonicity: {violations_count:,}/{total_groups:,} groups removed ({violations_count/total_groups*100:.1f}%)"
        )
        return df_sorted[valid_mask]

    def apply_theoretical_consistency_filter(
        self, variance_indices: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Filter based on theoretical requirement: Average SVIX > Index SVIX
        """
        # Check all weighting schemes
        schemes = ["crsp", "compustat", "hybrid", "equal"]
        results = {}

        for scheme in schemes:
            col_name = f"variance_index_{scheme}"
            if col_name in variance_indices.columns:
                valid_data = variance_indices.dropna(subset=[col_name, "svix_index"])
                if len(valid_data) > 0:
                    condition = valid_data[col_name] > valid_data["svix_index"]
                    results[scheme] = {
                        "total": len(valid_data),
                        "consistent": condition.sum(),
                        "pct_consistent": condition.mean() * 100,
                    }
                    print(
                        f"{scheme.upper()}: {results[scheme]['consistent']}/{results[scheme]['total']} ({results[scheme]['pct_consistent']:.1f}%) consistent"
                    )

        return results

    def _print_concise_summary(self, original_data, filtered_data, variance_indices):
        """Print 2-3 line summary."""
        retention = len(filtered_data) / len(original_data) * 100
        n_combinations = len(variance_indices) if len(variance_indices) > 0 else 0

        schemes = ["crsp", "compustat", "hybrid", "equal"]
        valid_schemes = [
            s
            for s in schemes
            if f"variance_index_{s}" in variance_indices.columns
            and variance_indices[f"variance_index_{s}"].notna().sum() > 0
        ]

        print(
            f"Analysis complete: {len(original_data):,} → {len(filtered_data):,} records ({retention:.1f}% retained)"
        )
        print(
            f"Generated {n_combinations:,} variance indices across {len(valid_schemes)} weighting schemes: {', '.join(valid_schemes)}"
        )
