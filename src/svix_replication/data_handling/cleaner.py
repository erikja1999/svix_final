import pandas as pd

from ..config import ReplicationConfig


class Cleaner:

    def __init__(
        self,
        config: ReplicationConfig,
    ):
        self.config = config

    def _clean_option_data(self, df: pd.DataFrame, max_days, diagnostics=None):
        """Cleans option data following Martin (2017) for SVIX calculation. Different from the data cleaning for forward price calculation since

        Args:
            df (pd.DataFrame): Dataframe from merging option data with underlying prices.
            max_days_to_expiry (int, optional): Max days to expiry. Defaults to 550.

        Returns:
            pd.DataFrame: Data frame with cleaned option data ready for SVIX calculation.
        """

        initial_count = len(df)
        print(f"Total Loaded Options {len(df):,}")
        if diagnostics:
            diagnostics.log("Total Loaded Options", df)

        # Calculate additional columns: days to expiry, mid price
        df["days_to_expiry"] = (df["adjusted_exdate"] - df["date"]).dt.days
        df["mid_price"] = (df["bid"] + df["offer"]) / 2.0

        # 1. Filter out days to expiry greater than max_days_to_expiry
        df = df[df["days_to_expiry"] < max_days].copy()
        print(f"Options < 550 days to expiry {len(df):,}|{len(df)/initial_count:.1%}")
        if diagnostics:
            diagnostics.log("Options < 550 days to expiry", df)

        # 2. Delete all replicated entries
        df = df.drop_duplicates(
            subset=["date", "adjusted_exdate", "option_type", "strike_price"]
        )
        print(f"Deleting duplicates {len(df):,}|{len(df)/initial_count:.1%}")
        if diagnostics:
            diagnostics.log("Deleting duplicates", df)

        # 3. Select lower option price for each strike price
        idx_of_min_price = df.groupby(["date", "adjusted_exdate", "strike_price"])[
            "mid_price"
        ].idxmin()
        df = df.loc[idx_of_min_price].reset_index(drop=True)
        print(f"Selecting lower prices{len(df):,}|{len(df)/initial_count:.1%}")
        if diagnostics:
            diagnostics.log("Selecting lower prices", df)

        # 5. Delete quarterly options by only excluding pm settlement options and monthly options
        df["expiry_indicator"] = (
            df["expiry_indicator"].astype("string").str.strip().str.lower()
        )
        df = df[~df["expiry_indicator"].isin(["m", "w"])].copy()
        df = df[df["am_settlement"] != 0].copy()
        df["am_settlement"] = (
            pd.to_numeric(df["am_settlement"], errors="coerce").fillna(0).astype(int)
        )
        print(f"Without quarterly options {len(df):,}|{len(df)/initial_count:.1%}")
        if diagnostics:
            diagnostics.log("Deleting zero bids", df)

        # # 4. Delete all options with highest closing bid of zero
        df = df[df["bid"] > 0].copy()
        print(f"Deleting zero bids {len(df):,}|{len(df)/initial_count:.1%}")
        if diagnostics:
            diagnostics.log("Without quarterly options", df)

        # Additional data quality checks: negative prices and bid > offer
        negative_price_count = len(df[df["mid_price"] <= 0])
        df = df[df["mid_price"] > 0].copy()

        bid_ask_error_count = len(df[df["bid"] > df["offer"]])
        df = df[df["bid"] <= df["offer"]].copy()

        print(f"Negative Prices: {negative_price_count:,}")
        print(f"Bid > Offer: {bid_ask_error_count:,}")
        print(f"Remaining: {len(df):,}")

        # Normalize strike columns (are multiplied by 1000)
        df["strike_price"] = df["strike_price"] / 1000

        # Define columns to keep in the final DataFrame for further calculation
        df = df[self.config.cols_final_options_cleaning].copy()

        # Sort by date, expiration, and strike for easier processing
        df_clean_svix = df.sort_values(self.config.cols_sorting).reset_index(drop=True)

        return df_clean_svix

    def _clean_for_forward_price(self, df: pd.DataFrame, max_days, diagnostics=None):
        """Cleans option data following CBOE methodology for forward price calculation. Is seperate from SVIX cleaning since call and put mid prices
        are needed for the same date, exdate and strike price fo forward price calculation.

        Args:
            df (pd.DataFrame): Dataframe from merging option data with underlying prices. Same structure as in clean_option_data_svix().
            max_days_to_expiry (int, optional): For filtering purposes. Defaults to 550.

        Returns:
            pd.DataFrame: Data frame with cleaned option data ready for forward price calculation
        """

        initial_count = len(df)
        print(f"Forwards: Total Loaded Options {len(df):,}")
        if diagnostics:
            diagnostics.log("Forwards: Total Loaded Options", df)

        # Calculate additional columns: days to expiry, mid price, weekday, monthday
        df["option_type"] = df["option_type"].astype(str).str.upper()
        df["days_to_expiry"] = (df["adjusted_exdate"] - df["date"]).dt.days
        df["mid_price"] = (df["bid"] + df["offer"]) / 2.0

        # 1. Filter out days to expiry greater than max_days_to_expiry
        df = df[df["days_to_expiry"] < max_days].copy()
        print(
            f"Forwards: Options < 550 days to expiry {len(df):,}|{len(df)/initial_count:.1%}"
        )
        if diagnostics:
            diagnostics.log("Forwards: Options < 550 days to expiry", df)

        # 2. Delete all replicated entries
        df = df.drop_duplicates(
            subset=["date", "adjusted_exdate", "option_type", "strike_price"]
        )
        print(
            f"Forwards: Deleting duplicated entries {len(df):,}|{len(df)/initial_count:.1%}"
        )
        if diagnostics:
            diagnostics.log("Forwards: Deleting duplicated entries", df)

        # 3. Delete all options with negative closing bid
        df = df[df["bid"] >= 0].copy()

        # 4. Delete quarterly options by only excluding pm settlement options and monthly options
        df["expiry_indicator"] = (
            df["expiry_indicator"].astype("string").str.strip().str.lower()
        )
        df = df[~df["expiry_indicator"].isin(["m", "w"])].copy()
        df = df[df["am_settlement"] != 0].copy()
        df["am_settlement"] = (
            pd.to_numeric(df["am_settlement"], errors="coerce").fillna(0).astype(int)
        )
        print(
            f"Forwards: Without quarterly options {len(df):,}|{len(df)/initial_count:.1%}"
        )
        if diagnostics:
            diagnostics.log("Forwards: Without quarterly options", df)

        # 5. Pivot of table for forward price calculation
        # 5.1 Double check for remaining cases where the same option has different mid prices
        duplicate_check = df.duplicated(
            subset=["date", "adjusted_exdate", "option_type", "strike_price"],
            keep=False,
        )
        if duplicate_check.any():
            print(
                f"Warning: {duplicate_check.sum()} duplicate options found with different mid prices"
            )
            # Show examples
            print(
                df[duplicate_check]
                .sort_values(["date", "adjusted_exdate", "strike_price", "option_type"])
                .head()
            )
        else:
            print("No duplicate options found")

        # 5.2 Create the pivoted table
        df_pivoted = df.pivot_table(
            index=self.config.cols_pivot_forward,
            columns="option_type",
            values=["mid_price", "bid", "offer"],
            aggfunc="first",  # Takes the first mid_price if there are duplicates, which should not happen after the check
        ).reset_index()

        # 5.3 Flatten and rename the columns for clarity
        df_pivoted.columns.name = None  # Remove the 'option_type' label
        # Flatten MultiIndex columns
        new_columns = []
        for col in df_pivoted.columns:
            if isinstance(col, tuple) and col[1]:  # Multi-level column
                new_columns.append(f"{col[0]}_{col[1]}")
            else:  # Single-level column
                new_columns.append(col[0] if isinstance(col, tuple) else col)

        df_pivoted.columns = new_columns

        # Now rename with the flattened column names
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
        df_pivoted = df_pivoted[self.config.cols_final_forwards_cleaning].copy()

        # Sort by date, expiration, and strike for easier processing
        df_clean_forward = df_pivoted.sort_values(self.config.cols_sorting).reset_index(
            drop=True
        )

        print(f"    Deleted entries {(initial_count)-len(df_clean_forward):,}")
        print(f"    Final dataset option records {len(df_clean_forward):,}")

        return df_clean_forward
