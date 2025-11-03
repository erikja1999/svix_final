import pandas as pd

from ..config import ReplicationConfig
from .timestamps import TimestampAdjuster
from .cleaner import Cleaner


class DataProcessor:
    """Orchestrates the different processing steps"""

    def __init__(
        self,
        config: ReplicationConfig,
        mode: str = "index_options",  # "index_options" or "stock_options"
    ):
        self.adjust = TimestampAdjuster()
        self.cleaner = Cleaner(config)
        self.mode = mode

    def _merge_underlying_prices_into_options(
        self, df_options: pd.DataFrame, df_underlying: pd.DataFrame
    ):
        """Merges option data with underlying prices on date.

        Args:
            df (pd.DataFrame): source of option data.
            df_underlying (pd.DataFrame): source of underlying prices.

        Returns:
            pd.DataFrame: Date frame with merged option data and underlying prices.
        """

        # Merge on date
        df_merged = df_options.merge(
            df_underlying, left_on="date", right_index=True, how="left"
        )

        # Check for missing underlying prices
        missing_prices = df_merged["underlying_price"].isnull().sum()
        if missing_prices > 0:
            print(
                f"Warning: {missing_prices:,} option records missing underlying prices"
            )

        print(f"    Successfully merged, number of records {len(df_merged):,} ")

        return df_merged

    def process(
        self,
        df_options: pd.DataFrame,
        df_underlying: pd.DataFrame,
        df_yield_curves: pd.DataFrame,
        max_days: int,
        diagnostics_svix=None,
        diagnostics_forward=None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        df_merged = self._merge_underlying_prices_into_options(
            df_options, df_underlying
        )
        df_adjusted = self.adjust.adjust_option_timestamp(df_merged)
        return (
            self.cleaner._clean_option_data(df_adjusted, max_days, diagnostics_svix),
            self.cleaner._clean_for_forward_price(
                df_adjusted, max_days, diagnostics_forward
            ),
        )
