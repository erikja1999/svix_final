import pandas as pd

from ..utils import CalculationNotPossible, SkipLogger


class BracketMethod:
    """Method of CBOE that chooses near and next option sets for a specific date and
    term combination.
    """

    def __init__(self):
        self.skip_logger = SkipLogger()

    def bracket_method(
        self,
        df_svix: pd.DataFrame,
        df_forward: pd.DataFrame,
        term: int,
        date: pd.Timestamp,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        pd.Timestamp,
        pd.Timestamp,
    ]:
        # Choose Near and Next option set
        near_s, next_s, exdate_near_s, exdate_next_s = self._choose_options(
            df=df_svix, term=term, date=date
        )
        near_f, next_f, exdate_near_f, exdate_next_f = self._choose_options(
            df=df_forward, term=term, date=date
        )

        # Validate and return exdates
        if exdate_near_s != exdate_near_f or exdate_next_s != exdate_next_f:
            raise CalculationNotPossible(
                "Mismatched expiries between SVIX and forward", severe=True
            )

        if exdate_near_s >= exdate_next_s:
            reason = f"Invalid ordering: near={exdate_near_s.date()} vs next={exdate_next_s.date()}"
            raise CalculationNotPossible(reason, severe=True)

        return near_s, next_s, near_f, next_f, exdate_near_s, exdate_next_s

    def _choose_options(
        self, df: pd.DataFrame, term: int, date: pd.Timestamp
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
        """Optimized version using .loc[] with pre-sorted data."""
        # 1. FAST date filtering using sorted data + .loc
        start_idx = df["date"].searchsorted(date)
        end_idx = df["date"].searchsorted(date + pd.Timedelta(days=1))
        available_options = df.iloc[start_idx:end_idx].copy()

        if len(available_options) == 0:
            reason = "No options found."
            raise CalculationNotPossible(reason, severe=True)

        # Get unique expirations with days to expiration larger than 7 days
        exdates = available_options["adjusted_exdate"].drop_duplicates().values

        if len(exdates) == 0:
            reason = "No expiration dates found."
            raise CalculationNotPossible(reason, severe=True)

        valid_exdates = exdates[exdates >= (date + pd.Timedelta(days=7))]

        if len(valid_exdates) < 2:
            reason = "Not enough valid expiration dates found."
            raise CalculationNotPossible(reason, severe=True)

        # Convert to numpy for faster operations
        const_maturity_date_n = date + pd.Timedelta(days=term)
        exdates_array = pd.to_datetime(valid_exdates).values.astype("datetime64[D]")
        maturity_date = const_maturity_date_n.to_numpy().astype("datetime64[D]")

        # Near-term selection
        near_mask = exdates_array <= maturity_date

        if near_mask.any():
            near_term_exdate = exdates_array[near_mask].max()
        else:
            # If there are no exdates that are smaller then the term date, the smallest date after the term date is chosen.
            near_term_exdate = exdates_array.min()
            reason = f"NO SKIPPING: Near exdate > Term exdate"
            self.skip_logger.log(date, term, reason)

        # Next-term selection
        next_mask = exdates_array > near_term_exdate

        if not next_mask.any():
            if near_term_exdate == const_maturity_date_n:
                reason = "No next date candidates (Near Date = Term Date)."
            else:
                reason = "No next candidates."
            raise CalculationNotPossible(reason, severe=True)
        next_term_exdate = exdates_array[next_mask].min()

        next_term_exdate = pd.Timestamp(next_term_exdate)
        near_term_exdate = pd.Timestamp(near_term_exdate)

        # 5. Fast final selection using .loc
        near_mask = available_options["adjusted_exdate"] == near_term_exdate
        next_mask = available_options["adjusted_exdate"] == next_term_exdate

        # 6. Give back data frames
        df_near = available_options.loc[near_mask]
        df_next = available_options.loc[next_mask]

        return df_near, df_next, near_term_exdate, next_term_exdate
