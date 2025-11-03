import pandas as pd
import numpy as np

from .crash_probability_calculation import CrashProbabilityCalculator
from .bracket_method_crash import BracketMethodCrash
from ..config import ReplicationConfig
from ..data_handling import DataPaths
from ..calculations import TimeParameters
from ..utils import Timer


class CrashPipeline:
    """Handles the crash proabability calculation for one date - term combination."""

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths,
        df_svix: pd.DataFrame,
        delta: int,
    ):
        """Initialize data and component handlers."""
        self.config = config
        self.paths = paths
        self.delta = delta
        self.df_puts = df_svix[df_svix["option_type"] == "P"].copy()

        # Initialize Components
        self.timing = Timer(config)
        self.crash_prob_calculator = CrashProbabilityCalculator()
        self.bracket_crash = BracketMethodCrash()
        self.time_parameter = TimeParameters()

        self._steps = [
            self._step_bracket,
            self._step_time_parameter,
            self._step_crash_probability,
        ]

    def run_one_term(self, date: pd.Timestamp, term: int) -> dict:
        """Execute all pipeline steps for a given date and term.

        Args:
            date (pd.Timestamp): Valuation date.
            term (int): Target term in days.

        Returns:
            dict: Aggregated results across all steps.
        """
        result = {"date": date, "term": term}
        for step in self._steps:
            bucket = step.__name__
            with self.timing.timer(bucket):
                result = step(result)
        return self._format_output(result)

    def _format_output(self, result: dict) -> dict:
        minimal_keys = [
            "date",
            "term",
            # Linear method (primary)
            "crash_prob_near",
            "crash_prob_next",
            "crash_prob_term",
            # Spline method (comparison)
            "crash_prob_spline_near",
            "crash_prob_spline_next",
            "crash_prob_spline_term",
            # NEW: Number of puts used
            "num_puts_near",
            "num_puts_next",
            # Other existing keys
            "underlying_price",
            "put_price_near",
            "put_price_next",
            "put_min_near",
            "put_min_next",
            "put_prime_near",
            "put_prime_next",
            "underlying_price_near",
            "underlying_price_next",
            "delta_strike_near",
            "delta_strike_next",
            "put_min_strike_near",
            "put_min_strike_next",
        ]
        return {k: result[k] for k in minimal_keys}

    def _step_time_parameter(self, result: dict) -> dict:
        """Compute time parameters for interpolation.

        Args:
            result (dict): Contains 'date', 'term', 'exdate_near', 'exdate_next'.

        Returns:
            dict: Updated with time parameters and minute counts.
        """
        # Get expiry dates from bracket results
        exdate_near = result["exdate_near"]
        exdate_next = result["exdate_next"]

        # Calculate for near and next terms
        near_params = self.time_parameter.calculate_time_parameter(
            date_ts=result["date"], exdate_ts=exdate_near, term=result["term"]
        )
        next_params = self.time_parameter.calculate_time_parameter(
            date_ts=result["date"], exdate_ts=exdate_next, term=result["term"]
        )

        result.update(
            {
                "term_date": near_params[0],
                "term_timestamp": near_params[1],
                "minutes_near": near_params[2],
                "minutes_next": next_params[2],
                "time_to_maturity_years_term": next_params[3],
                "time_to_maturity_years_near": near_params[4],
                "time_to_maturity_years_next": next_params[4],
                "minutes_per_year": near_params[5],
                "minutes_term": near_params[6],
            }
        )
        return result

    def _step_bracket(self, result: dict) -> dict:
        """Select near‑ and next‑term option sets and expiries.

        Args:
            result (dict): Intermediate results with 'date' and 'term'.

        Returns:
            dict: Updated with 'near_s', 'next_s', 'near_f', 'next_f',
                  'exdate_near', 'exdate_next'.
        """
        near_s, next_s, exdate_near, exdate_next = (
            self.bracket_crash.bracket_method_crash(
                df_puts=self.df_puts,
                term=result["term"],
                date=result["date"],
            )
        )
        underlying_price = float(
            self.df_puts.loc[
                self.df_puts["date"] == result["date"], "underlying_price"
            ].iloc[0]
        )

        result.update(
            {
                "near": near_s,
                "next": next_s,
                "exdate_near": exdate_near,
                "exdate_next": exdate_next,
                "underlying_price": underlying_price,
            }
        )
        return result

    def _step_crash_probability(self, result: dict) -> dict:
        """Calculate crash probabilities for near and next term options."""

        # Get results for near term (now returns 8 values)
        (
            crash_prob_linear_near,
            crash_prob_spline_near,  # New value
            put_price_near,
            put_min_near,
            put_prime_near,
            underlying_price_near,
            delta_strike_near,
            put_min_strike_near,
            number_puts_near,
        ) = self.crash_prob_calculator.calculate(
            underlying_price=result["underlying_price"],
            delta=self.delta,
            put_options=result["near"],
        )

        # Get results for next term (now returns 8 values)
        (
            crash_prob_linear_next,
            crash_prob_spline_next,
            put_price_next,
            put_min_next,
            put_prime_next,
            underlying_price_next,
            delta_strike_next,
            put_min_strike_next,
            number_puts_next,
        ) = self.crash_prob_calculator.calculate(
            underlying_price=result["underlying_price"],
            delta=self.delta,
            put_options=result["next"],
        )

        # Interpolate both linear and spline crash probabilities
        crash_prob_linear_term = self._interpolate_crash_probability(
            minutes_near=result["minutes_near"],
            minutes_next=result["minutes_next"],
            minutes_term=result["minutes_term"],
            prob_near=crash_prob_linear_near,
            prob_next=crash_prob_linear_next,
        )

        crash_prob_spline_term = self._interpolate_crash_probability(
            minutes_near=result["minutes_near"],
            minutes_next=result["minutes_next"],
            minutes_term=result["minutes_term"],
            prob_near=crash_prob_spline_near,
            prob_next=crash_prob_spline_next,
        )

        result.update(
            {
                # Linear method results (your primary method)
                "crash_prob_near": crash_prob_linear_near,
                "crash_prob_next": crash_prob_linear_next,
                "crash_prob_term": crash_prob_linear_term,
                # Spline method results (for comparison)
                "crash_prob_spline_near": crash_prob_spline_near,
                "crash_prob_spline_next": crash_prob_spline_next,
                "crash_prob_spline_term": crash_prob_spline_term,
                # Other existing values
                "put_price_near": put_price_near,
                "put_price_next": put_price_next,
                "put_min_near": put_min_near,
                "put_min_next": put_min_next,
                "put_prime_near": put_prime_near,
                "put_prime_next": put_prime_next,
                "underlying_price_near": underlying_price_near,
                "underlying_price_next": underlying_price_next,
                "delta_strike_near": delta_strike_near,
                "delta_strike_next": delta_strike_next,
                "put_min_strike_near": put_min_strike_near,
                "put_min_strike_next": put_min_strike_next,
                "num_puts_near": number_puts_near,
                "num_puts_next": number_puts_next,
            }
        )

        return result

    def _interpolate_crash_probability(
        self,
        minutes_near: int,
        minutes_next: int,
        minutes_term: int,
        prob_near: float,
        prob_next: float,
    ) -> float:
        """Interpolate crash probabilities between expiries using same time-weighting as VIX.

        Args:
            minutes_near: Minutes until near expiry
            minutes_next: Minutes until next expiry
            minutes_term: Target horizon in minutes
            prob_near: Near-term crash probability
            prob_next: Next-term crash probability
            [time_to_maturity]: Kept for signature consistency (unused)

        Returns:
            Interpolated crash probability
        """
        # Same weighting calculation as VIX
        weight_near = (minutes_next - minutes_term) / (minutes_next - minutes_near)
        weight_next = (minutes_term - minutes_near) / (minutes_next - minutes_near)

        if minutes_next == minutes_near:
            return (prob_near + prob_next) / 2
        if any(np.isnan([prob_near, prob_next])):
            return np.nan

        # Simple linear interpolation (no variance scaling needed)
        return (weight_near * prob_near) + (weight_next * prob_next)
