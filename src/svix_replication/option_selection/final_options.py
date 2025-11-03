import pandas as pd

from ..config import ReplicationConfig
from ..utils import CalculationNotPossible


class FinalOptions:
    """Select and assemble the final set of out-of-the-money options for VIX/SVIX calculations."""

    def __init__(self, config: ReplicationConfig):
        self.config = config
        self.validation_flags = {}  # Initialize as instance attribute

    def build_final_options(
        self,
        df_svix: pd.DataFrame,
        df_forward: pd.DataFrame,
        zero_strike: int,
        consec_zero_bid_filtering: bool = True,
        output_mode: str = "minimal",
    ) -> pd.DataFrame:
        """Construct the final options DataFrame for a given expiration.

        Filters the input DataFrame into OTM puts and calls, applies zero-bid filtering,
        and merges with the zero-strike midpoint row.

        Args:
            df_svix (pd.DataFrame):  DataFrame of option quotes for a single term (near or next) in unpivoted format.
            df_forward (pd.DataFrame): DataFrame in pivoted format (just for strike calc).
            zero_strike (int): Strike price at-the-money (zero strike) to include as midpoint.
            consec_zero_bid_filtering (bool): Whether to apply consecutive zero bid filtering.
            output_mode (str): 'minimal' or 'debug' - controls validation checks.

        Returns:
            pd.DataFrame: Final options set ordered by strike_price, containing puts, calls, and C/P row.
        """
        otm_puts = self._select_otm_puts(
            df_svix, zero_strike, consec_zero_bid_filtering
        )

        otm_calls = self._select_otm_calls(
            df_svix, zero_strike, consec_zero_bid_filtering
        )

        # Always check monotonicity but only store if in debug mode
        puts_mono = self.check_monotonicity(otm_puts, option_type="P")
        calls_mono = self.check_monotonicity(otm_calls, option_type="C")

        # Store validation flags
        self.validation_flags = {
            **puts_mono,
            **calls_mono,
            "put_size": len(otm_puts),
            "call_size": len(otm_calls),
        }

        # Add additional validation in debug mode
        if output_mode == "debug":
            self.validation_flags.update(
                {
                    "total_options": len(otm_puts)
                    + len(otm_calls)
                    + 1,  # +1 for C/P row
                }
            )

        return self._merge_options(
            df_forward=df_forward,
            otm_calls=otm_calls,
            otm_puts=otm_puts,
            zero_strike=zero_strike,
        )

    def get_validation_flags(self) -> dict:
        """Return the current validation flags.

        Returns:
            dict: Dictionary containing validation results.
        """
        return self.validation_flags.copy()

    def _select_otm_puts(
        self,
        df_svix: pd.DataFrame,
        zero_strike: int,
        consec_zero_bid_filtering: bool = True,
    ) -> pd.DataFrame:
        """Selects actual puts for vix/svix calculation.

        Note: According to CBEO methodology bids that are = 0 are to be included,
        to occasionally cut puts off that are behind to consecutive
        zero bid puts after sorting for strike price.

        Args:
            df_svix (pd.DataFrame): near_s or next_s.
            zero_strike (int): ATM strike price.
            consec_zero_bid_filtering (bool): Whether to apply consecutive zero bid filtering.

        Returns:
            pd.DataFrame: DataFrame with final puts used for calculation.
        """

        # Filter near and next term option data sets
        otm_puts = (
            df_svix[df_svix["option_type"] == "P"]
            .query("strike_price < @zero_strike")
            .sort_values("strike_price", ascending=False)
            .copy()
        )

        # Check if no OTM puts exist initially
        if otm_puts.empty:
            reason = "All OTM Puts options excluded - ante"
            raise CalculationNotPossible(reason, severe=True)

        if consec_zero_bid_filtering:
            otm_puts = self._filter_zero_bid_options(df=otm_puts)
            return otm_puts

        otm_puts = otm_puts[otm_puts["bid"] > 0]

        if otm_puts.empty:
            reason = f"All OTM options excluded - post"
            raise CalculationNotPossible(reason, severe=True)

        return otm_puts

    def _select_otm_calls(
        self,
        df_svix: pd.DataFrame,
        zero_strike: int,
        consec_zero_bid_filtering: bool = True,
    ) -> pd.DataFrame:
        """Selects actual calls for vix/svix calcualtion.

        Note: According to CBEO methodology bids that are = 0 are to be included,
        to occasionally cut calls off that are behind to consecutive zero bid puts
        after sorting for strike price.

        Args:
            df_svix (pd.DataFrame): near_s or next_s.
            zero_strike (int): ATM strike price.
            consec_zero_bid_filtering (bool): Whether to apply consecutive zero bid filtering.

        Returns:
            pd.DataFrame: DataFrame with final calls used for calculation.
        """

        # Filter near and next term option data sets
        otm_calls = (
            df_svix[df_svix["option_type"] == "C"]
            .query("strike_price > @zero_strike")
            .sort_values("strike_price", ascending=True)
            .copy()
        )

        # Check if no OTM calls exist initially
        if otm_calls.empty:
            reason = "All OTM Calls options excluded - ante"
            raise CalculationNotPossible(reason, severe=True)

        if consec_zero_bid_filtering:
            otm_calls = self._filter_zero_bid_options(df=otm_calls)
            return otm_calls

        otm_calls = otm_calls[otm_calls["bid"] > 0]

        if otm_calls.empty:
            reason = f"All OTM options excluded - post"
            raise CalculationNotPossible(reason, severe=True)

        return otm_calls

    def _filter_zero_bid_options(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove options with zero bid or zero offer beyond the first consecutive zero.

        Args:
            df: DataFrame of OTM options (puts or calls).

        Returns:
            DataFrame: Options remaining after zero-bid filtering.

        Raises:
            CalculationNotPossible: If all options are removed post-filtering.
        """
        zero_mask = df["bid"] == 0
        consec = zero_mask & zero_mask.shift(-1)

        if consec.any():
            stop_index = consec[consec].index[0]
            df = df.loc[:stop_index]

        df = df[df["bid"] > 0]

        if df.empty:
            reason = f"All OTM options excluded - post"
            raise CalculationNotPossible(reason, severe=True)

        return df

    def _merge_options(
        self,
        df_forward: pd.DataFrame,
        otm_calls: pd.DataFrame,
        otm_puts: pd.DataFrame,
        zero_strike: int,
    ) -> pd.DataFrame:
        """Function that merges otm put and calls, and additionally adds a row
        containing the mid price of the put and call of the zero strike.

        Args:
            df_forward (pd.DataFrame): DataFrame, eg. "near_f", used for forward price calculation to option zero strike midprice.
            otm_calls (pd.DataFrame): OTM call options.
            otm_puts (pd.DataFrame): OTM put options.
            zero_strike (int): Zero strike price.

        Raises:
            CalculationNotPossible: Raises error if the same strike is part of the final set multiple times
            CalculationNotPossible: Raises error if the mid price of call and put of zero strike is part of the set multiple times

        Returns:
            pd.DataFrame: Returns data set of final options
        """
        # Define all needed cells for zero strike row
        zero_row = self._create_zero_strike_row(
            df_forward=df_forward, zero_strike=zero_strike
        )

        # Merge all data sets (otm calls and puts, and zero strike row)
        options = (
            pd.concat([otm_puts, otm_calls, zero_row], ignore_index=True)
            .sort_values("strike_price")[self.config.cols_final_options]
            .copy()
        )

        self._validate_options_set(options)

        return options

    def _create_zero_strike_row(
        self, df_forward: pd.DataFrame, zero_strike: int
    ) -> pd.DataFrame:
        """Generate the zero-strike row by averaging call and put mid prices.

        Args:
            df_forward (pd.DataFrame): Original DataFrame containing both call and put columns.
            zero_strike (int): Strike price at which to compute the midpoint.

        Returns:
            pd.DataFrame: Single-row DataFrame with option_type "C/P" and averaged mid_price.
        """
        zero_row = (
            df_forward.loc[df_forward["strike_price"] == zero_strike]
            .copy()
            .assign(
                option_type="C/P",
                mid_price=(lambda d: (d["call_mid_price"] + d["put_mid_price"]) / 2),
                date_timestamp=df_forward["date_timestamp"].iat[0],
                adjusted_exdate=df_forward["adjusted_exdate"].iat[0],
                adjusted_exdate_timestamp=df_forward["adjusted_exdate_timestamp"].iat[
                    0
                ],
            )
        )
        return zero_row

    def _validate_options_set(self, options: pd.DataFrame):
        """Ensure the final options set meets CBOE uniqueness requirements.

        Args:
            options (pd.DataFrame): Final DataFrame of options to validate.

        Raises:
            CalculationNotPossible: If duplicate strikes or multiple C/P rows are found.
        """
        # Verify strikes are unique
        if options["strike_price"].duplicated().any():
            reason = "Duplicate strikes detected."
            raise CalculationNotPossible(reason, severe=True)

        # Validate single C/P entry
        if (options["option_type"] == "C/P").sum() > 1:
            reason = "Multiple zero strikes detected."
            raise CalculationNotPossible(reason, severe=True)

    def check_monotonicity(self, options: pd.DataFrame, option_type: str) -> dict:
        """Check monotonicity of mid prices for puts or calls.

        Args:
            options (pd.DataFrame): Options of one type (puts or calls).
            option_type (str): 'P' for puts or 'C' for calls.

        Returns:
            dict: Dictionary with monotonicity flag and number of violations.
        """
        if options.empty:
            return {
                f"{option_type}_monotonic": None,
                f"{option_type}_violations": None,
            }

        # Sort direction depends on type
        ascending = option_type == "C"
        options_sorted = options.sort_values("strike_price", ascending=ascending)

        # Compute differences in mid prices
        mid_prices = options_sorted["mid_price"].values
        diffs = mid_prices[1:] - mid_prices[:-1]

        if ascending:
            # Calls: Should be non-decreasing → diff >= 0
            violations = (diffs < 0).sum()
        else:
            # Puts: Should be non-increasing → diff <= 0
            violations = (diffs > 0).sum()

        return {
            f"{option_type}_monotonic": violations == 0,
            f"{option_type}_violations": int(violations),
        }
