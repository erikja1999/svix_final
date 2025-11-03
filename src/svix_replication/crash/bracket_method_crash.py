import pandas as pd
from ..utils import CalculationNotPossible, SkipLogger


class BracketMethodCrash:
    """Selects near and next-term PUT options for a specific date and term,
    used for crash probability estimation.
    """

    def __init__(self):
        self.skip_logger = SkipLogger()

    def bracket_method_crash(
        self,
        df_puts: pd.DataFrame,
        term: int,
        date: pd.Timestamp,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
        """Main method: filters only puts and selects near and next term expiries."""

        # Choose near and next option sets
        near_df, next_df, exdate_near, exdate_next = self._choose_options(
            df=df_puts, term=term, date=date
        )

        return near_df, next_df, exdate_near, exdate_next

    def _choose_options(
        self, df: pd.DataFrame, term: int, date: pd.Timestamp
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
        """Internal method to select near and next expiry PUT options."""
        start_idx = df["date"].searchsorted(date)
        end_idx = df["date"].searchsorted(date + pd.Timedelta(days=1))
        available_options = df.iloc[start_idx:end_idx].copy()

        if len(available_options) == 0:
            raise CalculationNotPossible("No options found.", severe=True)

        # Identify expirations after 7 days
        exdates = available_options["adjusted_exdate"].drop_duplicates().values
        valid_exdates = exdates[exdates >= (date + pd.Timedelta(days=7))]

        if len(valid_exdates) < 2:
            raise CalculationNotPossible(
                "Not enough valid expiration dates.", severe=True
            )

        # Select near and next
        maturity_target = (
            (date + pd.Timedelta(days=term)).to_numpy().astype("datetime64[D]")
        )
        exdates_array = pd.to_datetime(valid_exdates).values.astype("datetime64[D]")

        # Near-term expiry is the closest before or equal to maturity target
        if (exdates_array <= maturity_target).any():
            near_exdate = exdates_array[exdates_array <= maturity_target].max()
        else:
            near_exdate = exdates_array.min()
            self.skip_logger.log(date, term, "NO SKIPPING: Near exdate > Term target")

        # Next-term expiry is the next one after the near
        if not (exdates_array > near_exdate).any():
            raise CalculationNotPossible("No valid next expiry found.", severe=True)

        next_exdate = exdates_array[exdates_array > near_exdate].min()

        # Select final data
        near_df = available_options[
            available_options["adjusted_exdate"] == pd.Timestamp(near_exdate)
        ]
        next_df = available_options[
            available_options["adjusted_exdate"] == pd.Timestamp(next_exdate)
        ]

        return near_df, next_df, pd.Timestamp(near_exdate), pd.Timestamp(next_exdate)
