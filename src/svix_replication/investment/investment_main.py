import sys
import pandas as pd
from datetime import datetime

sys.path.append("src")
from svix_replication.investment import InvestmentStrategy
from svix_replication.config import ReplicationConfig
from svix_replication.data_handling import DataPaths, WRDSLoader

# Configuration
DEFAULT_CSV_PATH = "data/results/20250802_162645_new_debug_full_time.csv"
MAX_DATE = "2012-01-31"
START_DATE = "1996-01-04"
END_DATE = "2023-08-01"


def investment_main(csv_path: str = DEFAULT_CSV_PATH, max_date: str = MAX_DATE):
    config = ReplicationConfig.default()
    paths = DataPaths(start_date=START_DATE, end_date=END_DATE)
    wrds_loader = WRDSLoader(config)  # Add this line

    strategy = InvestmentStrategy(config, paths, wrds_loader, path_svix=csv_path)
    df = strategy.run(save=False, max_date=max_date)

    # Performance metrics
    break_date = pd.to_datetime(max_date)
    replication_data = df[df["date"] <= break_date].copy()

    strategy_ret = replication_data["portfolio_return_daily_cc_crsp_log"]
    market_ret = replication_data["market_return_daily_crsp_log"]

    strategy_sharpe = strategy_ret.mean() / strategy_ret.std()
    market_sharpe = market_ret.mean() / market_ret.std()

    print(f"Strategy Sharpe: {strategy_sharpe:.4f}")
    print(f"Market Sharpe: {market_sharpe:.4f}")
    print(f"Mean weight: {df['market_ratio_scaled'].mean():.3f}")

    return df


if __name__ == "__main__":
    df = investment_main()
