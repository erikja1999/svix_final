"""
ERP Puzzle
Does back-of-the-envelope calculations
to motivate ERP Puzzle.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from svix_replication import WRDSLoader, ReplicationConfig

# Load classes and variables
config = ReplicationConfig.default()
loader = WRDSLoader(config)
start_date = datetime(1962, 1, 1)
end_date = datetime(2020, 12, 31)

# S&P 500 data
sp500_data = loader._load_underlying_wrds(start_date, end_date).dropna()

# T-bill data
tbill_query = f"""
SELECT caldt AS date, t90ret/100 AS risk_free_rate
FROM crsp_a_indexes.mcti
WHERE caldt BETWEEN '{start_date:%Y-%m-%d}' AND '{end_date:%Y-%m-%d}'
AND t90ret IS NOT NULL
"""
tbill_data = loader.db.raw_sql(tbill_query)
tbill_data["date"] = pd.to_datetime(tbill_data["date"])

# Forward fill T-bill rates to daily frequency
date_range = pd.date_range(
    start=sp500_data["date"].min(), end=sp500_data["date"].max(), freq="D"
)
daily_dates = pd.DataFrame({"date": date_range})

# Merge and forward fill
tbill_daily = daily_dates.merge(
    tbill_data[["date", "risk_free_rate"]], on="date", how="left"
)
tbill_daily["risk_free_rate"] = tbill_daily["risk_free_rate"].fillna(method="ffill")

# Merge and calculate excess returns
market_data = sp500_data.merge(tbill_daily, on="date", how="inner")

# Use continuous returns for HJ bound
market_data["log_return"] = np.log(1 + market_data["underlying_return"])
market_data["log_rf"] = np.log(1 + market_data["risk_free_rate"])
market_data["log_excess_return"] = market_data["log_return"] - market_data["log_rf"]

# Annualized statistics (continuous)
mean_excess_return = market_data["log_excess_return"].mean() * 252
std_excess_return = market_data["log_excess_return"].std() * np.sqrt(252)
sharpe_ratio = mean_excess_return / std_excess_return

# Consumption volatility
cay_data = pd.read_csv("data/source/cay_current.csv")
cay_data["date"] = pd.to_datetime(cay_data["date"])
cay_data = cay_data.sort_values("date")
consumption_vol = cay_data["c"].diff().dropna().std() * 2

# Hansen-Jagannathan bound
implied_gamma = abs(sharpe_ratio) / consumption_vol

print(f"Final Results (Continuous Returns):")
print(
    f"Data period: {market_data['date'].min().year}--{market_data['date'].max().year}"
)
print(f"Mean S&P 500 return: {(market_data['log_return'].mean() * 252):.1%}")
print(f"S&P 500 volatility: {(market_data['log_return'].std() * np.sqrt(252)):.1%}")
print(f"Mean T-bill rate: {(market_data['log_rf'].mean() * 252):.1%}")
print(f"Excess return: {mean_excess_return:.1%}")
print(f"Volatility: {std_excess_return:.1%}")
print(f"Sharpe ratio: {sharpe_ratio:.3f}")
print(
    f"Consumption data period: {cay_data['date'].min().year}--{cay_data['date'].max().year}"
)
print(f"Consumption volatility: {consumption_vol:.1%}")
print(f"Implied γ: {implied_gamma:.1f}")
