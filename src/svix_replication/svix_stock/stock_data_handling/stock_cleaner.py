import pandas as pd
from ...config import ReplicationConfig


class StockCleaner:
    """Cleaner specifically for stock options data following Martin (2017) methodology."""

    def __init__(self, config: ReplicationConfig):
        self.config = config

    def clean_option_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans option data following Martin (2017) for SVIX calculation."""

        initial_count = len(df)
        print(f"Total Loaded Options {len(df):,}")

        # 0) Derived columns
        df["days_to_expiry"] = (df["adjusted_exdate"] - df["date"]).dt.days
        df["mid_price"] = (df["bid"] + df["offer"]) / 2.0

        # 1) Maturity filter - SKIPPED for stock options by design
        print("Stock mode: skipping max_days filter")

        # 2) De-dup keys - include secid for stock options
        dup_keys = ["date", "secid", "adjusted_exdate", "option_type", "strike_price"]
        df = df.drop_duplicates(subset=dup_keys)
        print(f"Deleting duplicates {len(df):,}|{len(df)/initial_count:.1%}")

        # 3) Pick lower mid per (date × secid × exdate × strike)
        grp_keys_min = ["date", "secid", "adjusted_exdate", "strike_price"]
        idx_of_min_price = df.groupby(grp_keys_min)["mid_price"].idxmin()
        # Remove any NaN values that might cause issues
        idx_of_min_price = idx_of_min_price.dropna()
        df = df.loc[idx_of_min_price].reset_index(drop=True)
        print(f"Selecting lower prices {len(df):,}|{len(df)/initial_count:.1%}")

        # 4) Keep only standard options (exclude weeklies)
        df = df[df["expiry_indicator"].isna()].copy()
        print(f"Excluding weekly options {len(df):,}|{len(df)/initial_count:.1%}")

        # 5) Quote sanity checks
        df = df[df["bid"] > 0].copy()
        print(f"Deleting zero bids {len(df):,}|{len(df)/initial_count:.1%}")

        neg_mid = (df["mid_price"] <= 0).sum()
        df = df[df["mid_price"] > 0].copy()

        bad_spread = (df["bid"] > df["offer"]).sum()
        df = df[df["bid"] <= df["offer"]].copy()

        print(f"Negative Prices: {neg_mid:,}")
        print(f"Bid > Offer: {bad_spread:,}")
        print(f"Remaining: {len(df):,}")

        # 6) Normalize strike
        df["strike_price"] = df["strike_price"] / 1000

        # 7) Keep columns (ensure secid is kept for stock mode)
        cols_keep = list(self.config.cols_final_stock_options_cleaning)
        if "secid" not in cols_keep:
            cols_keep = ["secid"] + cols_keep
        df = df[cols_keep].copy()

        # 8) Sort (inject secid after date)
        sort_cols = list(self.config.cols_stock_sorting)
        df_clean_svix = df.sort_values(sort_cols).reset_index(drop=True)
        return df_clean_svix

    def clean_for_forward_price(self, df: pd.DataFrame, max_days: int) -> pd.DataFrame:
        """Cleans option data for forward price calculation."""

        initial_count = len(df)
        print(f"Forwards: Total Loaded Options {len(df):,}")

        # Calculate additional columns: days to expiry, mid price
        df["days_to_expiry"] = (df["adjusted_exdate"] - df["date"]).dt.days
        df["mid_price"] = (df["bid"] + df["offer"]) / 2.0

        # 1) Maturity filter - SKIPPED for stock options by design
        print("Stock mode: skipping max_days filter")

        # 2. Delete all replicated entries
        df = df.drop_duplicates(
            subset=["date", "secid", "adjusted_exdate", "option_type", "strike_price"]
        )
        print(
            f"Forwards: Deleting duplicated entries {len(df):,}|{len(df)/initial_count:.1%}"
        )

        # 3. Delete all options with negative closing bid
        df = df[df["bid"] >= 0].copy()

        # 4) Keep only standard options (exclude weeklies)
        df = df[df["expiry_indicator"].isna()].copy()
        print(f"Excluding weekly options {len(df):,}|{len(df)/initial_count:.1%}")

        # 5. Pivot table for forward price calculation
        # Check for remaining duplicates
        duplicate_check = df.duplicated(
            subset=["date", "secid", "adjusted_exdate", "option_type", "strike_price"],
            keep=False,
        )
        if duplicate_check.any():
            print(f"Warning: {duplicate_check.sum()} duplicate options found")

        # Create the pivoted table
        pivot_cols = [
            "date",
            "secid",
            "adjusted_exdate",
            "strike_price",
            "days_to_expiry",
        ]
        df_pivoted = df.pivot_table(
            index=pivot_cols,
            columns="option_type",
            values={"mid_price", "bid", "offer"},
            aggfunc="first",
        ).reset_index()

        # Flatten and rename columns
        df_pivoted.columns.name = None
        new_columns = []
        for col in df_pivoted.columns:
            if isinstance(col, tuple) and col[1]:
                new_columns.append(f"{col[0]}_{col[1]}")
            else:
                new_columns.append(col[0] if isinstance(col, tuple) else col)

        df_pivoted.columns = new_columns

        # Rename flattened columns
        df_pivoted = df_pivoted.rename(
            columns={
                "mid_price_C": "call_mid_price",
                "mid_price_P": "put_mid_price",
                "bid_C": "call_bid",
                "bid_P": "put_bid",
                "offer_C": "call_offer",
                "offer_P": "put_offer",
            }
        )

        # Adjust strike columns
        df_pivoted["strike_price"] = df_pivoted["strike_price"] / 1000

        # 5.4 Reorder columns
        df_pivoted = df_pivoted[self.config.cols_final_stock_forwards_cleaning].copy()

        # Sort by date, expiration, and strike for easier processing
        df_clean_forward = df_pivoted.sort_values(
            self.config.cols_stock_sorting
        ).reset_index(drop=True)

        print(f"    Deleted entries {initial_count - len(df_clean_forward):,}")
        print(f"    Final dataset option records {len(df_clean_forward):,}")

        return df_clean_forward
