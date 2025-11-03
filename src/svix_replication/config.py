"""
Replication Configurations
Contains general settings of all calculations.
Is loaded in each class.
"""

from dataclasses import dataclass
from typing import Dict, List
from collections import defaultdict


@dataclass
class ReplicationConfig:
    # Core mappings
    cboe_days_mapping: Dict[str, int]
    const_maturity_term_base: Dict[str, int]
    const_maturity_term_stock: Dict[str, int]

    # Column configurations
    cols_mapping_options: Dict[str, str]
    cols_mapping_underlying: Dict[str, str]
    cols_mapping_treasury: Dict[str, str]
    cols_mapping_stock_base: Dict[str, str]
    cols_required_options: List[str]
    cols_required_stock_base: List[str]
    cols_required_index_svix: List[str]
    cols_required_permno_gvkey: List[str]
    cols_pivot_forward: List[str]
    cols_final_options: List[str]
    cols_final_options_cleaning: List[str]
    cols_final_forwards_cleaning: List[str]
    cols_final_stock_forwards_cleaning: List[str]
    cols_final_stock_options_cleaning: List[str]
    cols_sorting: List[str]
    cols_stock_sorting: List[str]

    # Result configuartion
    results_dtype_debug: Dict[str, str]
    results_dtype_minimal: Dict[str, str]

    # Calculation configuration
    tol_days: float

    # Timing config
    timing: Dict[str, float]

    @classmethod
    def default(cls):
        """Basic Configuration for replication."""
        return cls(
            # CBOE official mapping from methodology document
            cboe_days_mapping={
                "1M": 30,  # 1 Mo
                "2M": 60,  # 2 Mo
                "3M": 91,  # 3 Mo (13-week T-bill)
                # "4M": 121,  # 4 Mo (17-week T-bill, part of yield curve set, but not part of CBOE Methodology
                "6M": 182,  # 6 Mo (26-week T-bill)
                "1Y": 365,  # 1 Yr
                "2Y": 730,  # 2 Yr
                "3Y": 1095,  # 3 Yr
                "5Y": 1825,  # 5 Yr
                "7Y": 2555,  # 7 Yr
                "10Y": 3650,  # 10 Yr
                "20Y": 7300,  # 20 Yr
                "30Y": 10950,  # 30 Yr
            },
            # Time horizons for CBOE VIX calculation
            const_maturity_term_base={
                "1M": 30,
                "2M": 60,
                "3M": 90,
                "6M": 180,
                "1Y": 360,
            },
            # Time horizons for SVIX calculations on stock basis
            const_maturity_term_stock={
                "1M": 30,
                "3M": 91,
                "6M": 182,
                "1Y": 365,
                "2Y": 730,
            },
            # Tolerance to interpret exdate "on the pillar" (on the same day as the par yield spot)
            tol_days=0.5,
            # Minimum required columns for option data processing
            cols_required_options=[
                "date",
                "exdate",
                "cp_flag",
                "strike_price",
                "best_bid",
                "best_offer",
                "am_settlement",
                "expiry_indicator",
            ],
            cols_required_stock_base=[
                "DlyCalDt",
                "PERMNO",
                "MbrStartDt",
                "MbrEndDt",
                "DlyPrc",
                "DlyRet",
                "DlyClose",
                "ShrOut",  # in '000s
            ],
            cols_required_index_svix=[
                "date",
                "term",
                "svix",
            ],
            cols_required_permno_gvkey=[
                "permno",
                "gvkey",
                "date_start",
                "date_end",
                "linktype",
                "linkprim",
            ],
            # Standardize column names for S&P 500 option data
            cols_mapping_options={
                "best_bid": "bid",
                "best_offer": "offer",
                "cp_flag": "option_type",
            },
            # Standardize column names for underlying data
            cols_mapping_underlying={
                "caldt": "date",
                "spindx": "underlying_price",
                "sprtrn": "underlying_return",
            },
            cols_mapping_stock_base={
                "DlyCalDt": "date",
                "PERMNO": "permno",
                "MbrStartDt": "index_member_start_date",
                "MbrEndDt": "index_member_end_date",
                "DlyPrc": "price",
                "DlyClose": "price_close",
                "DlyRet": "daily_return",
                "ShrOut": "shares_outstanding",
            },
            # Columns needed for the pivot for forward prices
            cols_pivot_forward=[
                "date",
                "date_timestamp",
                "exdate",
                "adjusted_exdate",
                "adjusted_exdate_timestamp",
                "strike_price",
                "underlying_price",
                "days_to_expiry",
            ],
            # Final relevant columns
            cols_final_options=[
                "date",
                "date_timestamp",
                "exdate",
                "adjusted_exdate",
                "adjusted_exdate_timestamp",
                "strike_price",
                "option_type",
                "mid_price",
                "bid",
                "offer",
                "days_to_expiry",
                "underlying_price",
            ],
            # Column order for final df for forward price calculation
            cols_final_forwards_cleaning=[
                "date",
                "date_timestamp",
                "exdate",
                "adjusted_exdate",
                "adjusted_exdate_timestamp",
                "strike_price",
                "call_mid_price",
                "put_mid_price",
                "call_bid",
                "put_bid",
                "call_offer",
                "put_offer",
                "days_to_expiry",
                "underlying_price",
            ],
            cols_final_stock_options_cleaning=[
                # Core identifiers and dates
                "date",
                "secid",
                "permno",
                "gvkey",
                # Stock data
                "price",
                "daily_return",
                "price_close",
                "shares_outstanding",
                # Options data
                "adjusted_exdate",
                "strike_price",
                "option_type",
                "bid",
                "offer",
                "days_to_expiry",
                "mid_price",
                # Optional for filtering/analysis
                "volume",
                "open_interest",
            ],
            cols_final_stock_forwards_cleaning=[
                "date",
                "secid",
                "adjusted_exdate",
                "strike_price",
                "days_to_expiry",
                "call_mid_price",
                "put_mid_price",
                "call_bid",
                "call_offer",
                "put_bid",
                "put_offer",
            ],
            # Columns that are needed in final option data set
            cols_final_options_cleaning=[
                "date",
                "date_timestamp",
                "exdate",
                "adjusted_exdate",
                "adjusted_exdate_timestamp",
                "strike_price",
                "option_type",
                "mid_price",
                "bid",
                "offer",
                "days_to_expiry",
                "underlying_price",
            ],
            # Columns for clean sorting
            cols_sorting=["date", "exdate", "strike_price", "days_to_expiry"],
            cols_stock_sorting=[
                "date",
                "secid",
                "adjusted_exdate",
                "strike_price",
                "days_to_expiry",
            ],
            # Header renaming mapping (original -> standardized)
            cols_mapping_treasury={
                "1 Mo": "1M",
                "2 Mo": "2M",
                "3 Mo": "3M",
                "4 Mo": "4M",  # Not used in CBOE methodology, but included in data from the US Treasury
                "6 Mo": "6M",
                "1 Yr": "1Y",
                "2 Yr": "2Y",
                "3 Yr": "3Y",
                "5 Yr": "5Y",
                "7 Yr": "7Y",
                "10 Yr": "10Y",
                "20 Yr": "20Y",
                "30 Yr": "30Y",
                "Date": "date",
            },
            # Dictionary to accumulate time per step
            timing=defaultdict(
                float,
                {
                    "_step_bracket": 0.0,
                    "_step_time_parameter": 0.0,
                    "_step_risk_free": 0.0,
                    "_step_forward": 0.0,
                    "_step_final_options": 0.0,
                    "_step_indices": 0.0,
                    "full_run": 0.0,
                    "data_loading": 0.0,
                    "_step_crash_probability": 0.0,
                },
            ),
            # Prepare final dataframe
            results_dtype_debug={
                "date": "datetime64[ns]",
                "date_ts": "datetime64[ns]",
                "term": "float32",
                "vix": "float64",
                "svix_near": "float64",
                "svix_next": "float64",
                "svix": "float64",
                "strike_contribution_svix_near": "float64",
                "strike_contribution_svix_next": "float64",
                "adj_term_svix_near": "float64",
                "adj_term_svix_next": "float64",
                "norm_factor_svix_near": "float64",
                "norm_factor_svix_next": "float64",
                "time_to_maturity_years_near": "float64",
                "time_to_maturity_years_next": "float64",
                "zero_strike_near": "float64",
                "zero_strike_next": "float64",
                "forward_near": "float64",
                "forward_next": "float64",
                "size_near": "float64",
                "size_next": "float64",
                "lower_bound": "float64",
                "size_near": "float32",
                "size_next": "float32",
                "days_near": "float32",
                "days_next": "float32",
                "days_term": "float32",
                "risk_free_rate_near": "float64",
                "risk_free_rate_next": "float64",
                "risk_free_rate_term": "float64",
                "cached": "bool",
                "error": "object",
            },
            # Preparation final data frame for minmal set
            results_dtype_minimal={
                "date": "datetime64[ns]",
                "date_ts": "datetime64[ns]",
                "term": "float32",
                "term_ts": "datetime64[ns]",
                "vix": "float64",
                "svix": "float64",
                "lower_bound": "float64",
                "risk_free_rate_term": "float64",
                "cached": "bool",
                "error": "object",
            },
        )
