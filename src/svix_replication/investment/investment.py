import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from svix_replication.calculations.risk_free_rate import RiskFreeRate
from svix_replication.config import ReplicationConfig
from svix_replication.data_handling import DataPaths, WRDSLoader
from ..data_handling.loader import DataLoader
from ..data_handling.processor import DataProcessor


class InvestmentStrategy:

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths,
        wrds_loader: WRDSLoader,
        path_svix: str = "data/results/20250725_113609_new.csv",
    ):
        self.loader = DataLoader(config, paths, wrds_loader)
        self.processor = DataProcessor(config)
        self.path_svix = path_svix
        self.config = config
        self.paths = paths
        self.risk_free = RiskFreeRate(config, paths)

    def _investment_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate the amount invested in the market rate and risk free rate"""
        df["market_ratio_raw"] = df["lower_bound"] / 100

        target_mean_weight = 0.35
        actual_mean_weight = df["market_ratio_raw"].mean()
        scaling_constant = target_mean_weight / actual_mean_weight
        df["market_ratio_scaled"] = df["market_ratio_raw"] * scaling_constant

        df["risk_free_ratio_scaled"] = 1 - df["market_ratio_scaled"]
        return df

    def _calculate_portfolio_returns(self, df_result: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate portfolio and market returns using different methodologies.

        Data Sources:
        - underlying_price: CRSP SPINDX (S&P 500 price levels, no dividends)
        - underlying_return: CRSP SPRTRN (S&P 500 arithmetic returns pre-calculated)

        Market Return Calculation Methods:
        - SELF: Self-calculated returns from SPINDX price levels
        * Arithmetic: (P_t / P_{t-1}) - 1
        * Log: ln(P_t / P_{t-1})
        - CRSP: Uses pre-calculated SPRTRN arithmetic returns
        * Converted to log: ln(1 + SPRTRN)

        Portfolio Construction:
        - Weighted combination of market and risk-free assets
        - Uses lagged weights (t-1) to avoid look-ahead bias
        """
        df = df_result.copy()

        # Self-calculated returns from CRSP SPINDX price levels
        df["market_return_daily_self"] = df[
            "underlying_price"
        ].pct_change()  # Arithmetic
        df["market_return_daily_self_log"] = np.log(
            df["underlying_price"]
        ).diff()  # Log

        # Arithmetic CRSP Return -> df["underlying_return"]

        # CRSP pre-calculated SPRTRN arithmetic returns converted to log
        df["market_return_daily_crsp_log"] = np.log(1 + df["underlying_return"])

        self._validate_return_calculations(df)

        # Calculating daily risk-free returns
        rf_daily_returns = self._calculate_risk_free_returns(df_result["date"])
        df["risk_free_return_daily_cc"] = rf_daily_returns

        # Portfolio using CRSP simple returns + risk-free
        df["portfolio_return_daily_crsp"] = (
            df["market_ratio_scaled"].shift(1) * df["underlying_return"]
            + df["risk_free_ratio_scaled"].shift(1) * df["risk_free_return_daily_cc"]
        )

        # Portfolio using self-calculated log returns + risk-free
        df["portfolio_return_daily_cc_self_log"] = (
            df["market_ratio_scaled"].shift(1) * df["market_return_daily_self_log"]
            + df["risk_free_ratio_scaled"].shift(1) * df["risk_free_return_daily_cc"]
        )

        # Portfolio using CRSP log returns + risk-free
        df["portfolio_return_daily_cc_crsp_log"] = (
            df["market_ratio_scaled"].shift(1) * df["market_return_daily_crsp_log"]
            + df["risk_free_ratio_scaled"].shift(1) * df["risk_free_return_daily_cc"]
        )

        # Portfolio cumulative returns
        df["cumulative_return_strategy_crsp"] = np.exp(
            df["portfolio_return_daily_crsp"].fillna(0).cumsum()
        )
        df["cumulative_return_strategy_self_log"] = np.exp(
            df["portfolio_return_daily_cc_self_log"].fillna(0).cumsum()
        )
        df["cumulative_return_strategy_crsp_log"] = np.exp(
            df["portfolio_return_daily_cc_crsp_log"].fillna(0).cumsum()
        )

        # Market-only cumulative returns (for comparison)
        df["cumulative_return_market_crsp"] = np.exp(
            df["underlying_return"].fillna(0).cumsum()
        )
        df["cumulative_return_market_self_log"] = np.exp(
            df["market_return_daily_self_log"].fillna(0).cumsum()
        )
        df["cumulative_return_market_crsp_log"] = np.exp(
            df["market_return_daily_crsp_log"].fillna(0).cumsum()
        )

        # Risk-free cumulative return (for comparison)
        df["cumulative_return_risk_free"] = np.exp(
            df["risk_free_return_daily_cc"].fillna(0).cumsum()
        )

        return df

    def _calculate_risk_free_returns(self, dates: pd.Series) -> list:
        """
        Calculate daily risk-free returns from yield curve data.

        For each date, gets 30-day forward rate and converts from:
        Annual continuously compounded -> Daily continuously compounded
        """
        rf_daily_returns = []

        for date_str in dates:
            date = pd.to_datetime(date_str)
            exdate = date + pd.Timedelta(days=30)

            try:
                # Get annualized continuous compounded rate
                r_annual_cc, *_ = self.risk_free.calculate(exdate, date)
                # Convert to daily cc return (252 trading days assumption)
                r_daily_cc = r_annual_cc / 252
            except Exception as e:
                # Handle missing or bad yield curve data
                r_daily_cc = np.nan

            rf_daily_returns.append(r_daily_cc)

        return rf_daily_returns

    def _validate_return_calculations(self, df: pd.DataFrame) -> None:
        """
        Validate consistency between self-calculated and CRSP return calculations.

        Compares:
        1. Self-calculated arithmetic returns vs CRSP SPRTRN
        2. Self-calculated log returns vs converted CRSP log returns
        """
        # Remove NaN values for comparison
        valid_mask = ~(
            df["market_return_daily_self"].isna() | df["underlying_return"].isna()
        )

        if valid_mask.sum() == 0:
            print("Warning: No valid data points for return validation")
            return

        # Compare arithmetic returns: self vs CRSP
        self_arith = df.loc[valid_mask, "market_return_daily_self"]
        crsp_arith = df.loc[valid_mask, "underlying_return"]

        arith_diff = (self_arith - crsp_arith).abs()
        max_arith_diff = arith_diff.max()
        mean_arith_diff = arith_diff.mean()

        # Compare log returns: self vs converted CRSP
        self_log = df.loc[valid_mask, "market_return_daily_self_log"]
        crsp_log = df.loc[valid_mask, "market_return_daily_crsp_log"]

        log_diff = (self_log - crsp_log).abs()
        max_log_diff = log_diff.max()
        mean_log_diff = log_diff.mean()

        # Report validation results
        print("=== RETURN CALCULATION VALIDATION ===")
        print(f"Arithmetic Returns (Self vs CRSP SPRTRN):")
        print(f"  Max absolute difference: {max_arith_diff:.8f}")
        print(f"  Mean absolute difference: {mean_arith_diff:.8f}")

        print(f"Log Returns (Self vs Converted CRSP):")
        print(f"  Max absolute difference: {max_log_diff:.8f}")
        print(f"  Mean absolute difference: {mean_log_diff:.8f}")

        # Check for potential data quality issues
        print(f"\nData Quality Checks:")
        print(f"  Zero prices: {(df['underlying_price'] == 0).sum()}")
        print(f"  Negative prices: {(df['underlying_price'] < 0).sum()}")
        print(f"  Missing prices: {df['underlying_price'].isna().sum()}")
        print(f"  Missing CRSP returns: {df['underlying_return'].isna().sum()}")

    def run(
        self,
        save: bool = True,
        output_path: str = "data/results/strategy_output.csv",
        max_date: str = None,
    ) -> pd.DataFrame:
        """Execute full strategy pipeline."""
        df_result = pd.read_csv(self.path_svix)
        df_result = df_result[df_result["term"] == 30]
        df_result["date"] = pd.to_datetime(df_result["date"])

        if max_date is not None:
            cutoff = pd.to_datetime(max_date)
            df_result = df_result[df_result["date"] <= cutoff]

        df_underlying = self.loader._load_underlying()

        # Optionally filter underlying data to the same date range
        if max_date is not None:
            df_underlying.index = pd.to_datetime(df_underlying.index)
            df_underlying = df_underlying[df_underlying.index <= cutoff]

        df_merged = self.processor._merge_underlying_prices_into_options(
            df_options=df_result, df_underlying=df_underlying
        )
        df = self._investment_ratios(df=df_merged)
        df = self._calculate_portfolio_returns(df_result=df)

        # Performance Analysis
        df = self._analyze_performance(df)

        if save:
            df.to_csv(output_path, index=False)
            print(f"Results saved to {output_path}")
        return df

    def _analyze_performance(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze strategy performance with Sharpe ratios for different periods.

        Splits data into:
        - Replication period: <= 2012-01-31 (original paper timeframe)
        - Extension period: > 2012-01-31 (out-of-sample)
        - Total period: entire dataset
        """
        df = df.copy()
        break_date = pd.to_datetime("2012-01-31")

        # Excess returns (currently using raw returns, risk-free adjustment commented out)
        df["strategy_return_crsp_log"] = df[
            "portfolio_return_daily_cc_crsp_log"
        ]  # - df["risk_free_return_daily_cc"]
        df["market_return_crsp_log"] = df[
            "market_return_daily_crsp_log"
        ]  # - df["risk_free_return_daily_cc"]
        df["strategy_return_arith_return"] = df["portfolio_return_daily_crsp"]
        df["market_return_arith_return"] = df[
            "underlying_return"
        ]  # - df["risk_free_return_daily_cc"]

        # Drop NaNs
        df = df.dropna(subset=["strategy_return_crsp_log", "market_return_crsp_log"])
        df = df.dropna(
            subset=["strategy_return_arith_return", "market_return_arith_return"]
        )

        # Split data by periods
        replication_data = df[df["date"] <= break_date].copy()
        extension_data = df[df["date"] > break_date].copy()

        # Compute Sharpe ratios for different periods and return types
        sharpe_strategy_crsp_log_total = (
            df["strategy_return_crsp_log"].mean() / df["strategy_return_crsp_log"].std()
        )
        sharpe_market_crsp_log_total = (
            df["market_return_crsp_log"].mean() / df["market_return_crsp_log"].std()
        )

        sharpe_strategy_replication_log = (
            replication_data["strategy_return_crsp_log"].mean()
            / replication_data["strategy_return_crsp_log"].std()
        )
        sharpe_market_replication_log = (
            replication_data["market_return_crsp_log"].mean()
            / replication_data["market_return_crsp_log"].std()
        )

        sharpe_strategy_extension_log = (
            extension_data["strategy_return_crsp_log"].mean()
            / extension_data["strategy_return_crsp_log"].std()
        )
        sharpe_market_extension_log = (
            extension_data["market_return_crsp_log"].mean()
            / extension_data["market_return_crsp_log"].std()
        )

        sharpe_strategy_replication_arith = (
            replication_data["strategy_return_arith_return"].mean()
            / replication_data["strategy_return_arith_return"].std()
        )
        sharpe_market_replication_arith = (
            replication_data["market_return_arith_return"].mean()
            / replication_data["market_return_arith_return"].std()
        )

        # Print performance summary
        print("\n=== STRATEGY PERFORMANCE ANALYSIS ===")
        print(
            f"Total Period - Strategy: {sharpe_strategy_crsp_log_total:.4f} | Market: {sharpe_market_crsp_log_total:.4f}"
        )
        print(
            f"Replication Period (Log) - Strategy: {sharpe_strategy_replication_log:.4f} | Market: {sharpe_market_replication_log:.4f}"
        )
        print(
            f"Extension Period (Log) - Strategy: {sharpe_strategy_extension_log:.4f} | Market: {sharpe_market_extension_log:.4f}"
        )
        print(
            f"Replication Period (Arith) - Strategy: {sharpe_strategy_replication_arith:.4f} | Market: {sharpe_market_replication_arith:.4f}"
        )

        return df


# === MAIN EXECUTION BLOCK ===
if __name__ == "__main__":
    # Initialize configuration and data paths (you might need to adjust this depending on your project setup)
    config = ReplicationConfig()
    paths = DataPaths()

    # Instantiate and run the strategy
    strategy = InvestmentStrategy(config=config, paths=paths)
    strategy.run()
