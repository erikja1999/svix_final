import pandas as pd

from .config import ReplicationConfig
from .data_handling import DataPaths
from .option_selection import BracketMethod, FinalOptions
from .calculations import TimeParameters, RiskFreeRate, ForwardAndZeroStrike
from .indices import IndicesPipeline
from .utils import Timer


class SingleTermPipeline:
    """Coordinate full pipeline for selecting options, computing time/rates, and indices."""

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths,
        df_forward: pd.DataFrame,
        df_svix: pd.DataFrame,
        df_yield_curve: pd.DataFrame,
        output_mode: str = "minimal",
        consec_zero_bid_filtering: bool = True,
    ):
        """Initialize data and component handlers."""
        self.config = config
        self.paths = paths
        self.df_yield_curve = df_yield_curve
        self.df_forward = df_forward
        self.df_svix = df_svix
        self.output_mode = output_mode
        self.consec_zero_bid_filtering = consec_zero_bid_filtering

        # Initialize Components
        self.timing = Timer(config)
        self.bracket = BracketMethod()
        self.time_parameter = TimeParameters()
        self.risk_free = RiskFreeRate(config, paths)
        self.forward = ForwardAndZeroStrike()
        self.builder = FinalOptions(config)
        self.indices = IndicesPipeline()

        self._steps = [
            self._step_bracket,
            self._step_time_parameter,
            self._step_risk_free,
            self._step_forward,
            self._step_final_options,
            self._step_indices,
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
        """Defines output of the Single Term Pipeline"""
        if self.output_mode == "minimal":
            # only the key summary fields
            minimal_keys = [
                "date",
                "term",
                "vix",
                "svix",
                "lower_bound",
                "risk_free_rate_term",
                "cached",
            ]
            return {k: result[k] for k in minimal_keys}

        # else debug: drop DataFrames, lists, tuples
        out = {}
        for k, v in result.items():
            if isinstance(v, (pd.DataFrame, list, tuple)):
                continue
            out[k] = v
        return out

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
        near_s, next_s, near_f, next_f, exdate_near_s, exdate_next_s = (
            self.bracket.bracket_method(
                df_svix=self.df_svix,
                df_forward=self.df_forward,
                term=result["term"],
                date=result["date"],
            )
        )
        result.update(
            {
                "near_s": near_s,
                "next_s": next_s,
                "near_f": near_f,
                "next_f": next_f,
                "exdate_near": exdate_near_s,
                "exdate_next": exdate_next_s,
            }
        )
        return result

    def _step_risk_free(self, result: dict) -> dict:
        """Retrieve risk‑free rates for near, next, and term dates.

        Args:
            result (dict): Contains 'date' and expiration dates.

        Returns:
            dict: Updated with rates and day counts.
        """
        # Vector of exdates
        exdates = [result["exdate_near"], result["exdate_next"], result["term_date"]]

        # Retrieve risk free rates
        rates, days = self.risk_free.calculate(date=result["date"], exdate=exdates)

        result.update(
            {
                **result,
                "risk_free_rate_near": rates[0],
                "risk_free_rate_next": rates[1],
                "risk_free_rate_term": rates[2],
                "days_near": days[0],
                "days_next": days[1],
                "days_term": days[2],
            }
        )
        return result

    def _step_forward(self, result: dict) -> dict:
        """Compute forward prices and zero‑strike levels.

        Args:
            result (dict): Contains 'near_f', 'next_f', rates, and TTMs.

        Returns:
            dict: Updated with 'zero_strike_near', 'forward_price_near',
                  'zero_strike_next', 'forward_price_next'.
        """
        # Near term calculations
        near_zero, near_forward = self.forward.calculate(
            df=result["near_f"],
            risk_free_rate=result["risk_free_rate_near"],
            time_to_maturity_years=result["time_to_maturity_years_near"],
        )

        # Next term calculations
        next_zero, next_forward = self.forward.calculate(
            df=result["next_f"],
            risk_free_rate=result["risk_free_rate_next"],
            time_to_maturity_years=result["time_to_maturity_years_next"],
        )

        result.update(
            {
                "zero_strike_near": near_zero,
                "forward_price_near": near_forward,
                "zero_strike_next": next_zero,
                "forward_price_next": next_forward,
            }
        )
        return result

    def _step_final_options(self, result: dict) -> dict:
        """Build final option sets at zero‑strike and capture validation flags.

        Args:
            result (dict): Contains 'near_s', 'next_s', and zero strikes.

        Returns:
            dict: Updated with 'final_options_near', 'final_options_next',
                and individual validation flags for both terms.
        """
        # Build near term options
        result["final_options_near"] = self.builder.build_final_options(
            df_svix=result["near_s"],
            df_forward=result["near_f"],
            zero_strike=result["zero_strike_near"],
            consec_zero_bid_filtering=self.consec_zero_bid_filtering,
            output_mode=self.output_mode,
        )
        near_validation = self.builder.get_validation_flags()

        # Build next term options
        result["final_options_next"] = self.builder.build_final_options(
            df_svix=result["next_s"],
            df_forward=result["next_f"],
            zero_strike=result["zero_strike_next"],
            consec_zero_bid_filtering=self.consec_zero_bid_filtering,
            output_mode=self.output_mode,
        )
        next_validation = self.builder.get_validation_flags()

        # Add individual flags with suffixes
        for k, v in near_validation.items():
            result[f"{k}_near"] = v
        for k, v in next_validation.items():
            result[f"{k}_next"] = v

        return result

    def _step_indices(self, result: dict) -> dict:
        """Calculate VIX, SVIX, and lower bound metrics.

        Args:
            result (dict): Contains option sets, times, forwards, strikes, rates.

        Returns:
            dict: Updated with index values and adjusted/normed vols, as well as diagnostic statistics for strike deltas and strike contributions.
        """

        # Calculate all values
        (
            vix_final,
            vix_near,
            vix_next,
            svix_final,
            svix_near,
            svix_next,
            lower_bound,
            strike_contribution_vix_near,
            adj_vix_near,
            norm_vix_near,
            strike_contribution_vix_next,
            adj_vix_next,
            norm_vix_next,
            strike_contribution_svix_near,
            adj_svix_near,
            norm_svix_near,
            strike_contribution_svix_next,
            adj_svix_next,
            norm_svix_next,
            delta_stats_near,
            delta_stats_next,
            stats_contribution_vix_near,
            stats_contribution_vix_next,
            stats_contribution_svix_near,
            stats_contribution_svix_next,
        ) = self.indices.calculate_indices(
            df_near=result["final_options_near"],
            df_next=result["final_options_next"],
            minutes_near=result["minutes_near"],
            minutes_next=result["minutes_next"],
            minutes_term=result["minutes_term"],
            time_to_maturity_near=result["time_to_maturity_years_near"],
            time_to_maturity_next=result["time_to_maturity_years_next"],
            time_to_maturity_term=result["time_to_maturity_years_term"],
            forward_price_near=result["forward_price_near"],
            forward_price_next=result["forward_price_next"],
            zero_strike_near=result["zero_strike_near"],
            zero_strike_next=result["zero_strike_next"],
            risk_free_rate_near=result["risk_free_rate_near"],
            risk_free_rate_next=result["risk_free_rate_next"],
            risk_free_rate_term=result["risk_free_rate_term"],
        )

        # Add the computed values to the result dictionary
        result["vix"] = vix_final
        result["vix_near"] = vix_near
        result["vix_next"] = vix_next
        result["svix"] = svix_final
        result["svix_near"] = svix_near
        result["svix_next"] = svix_next
        result["lower_bound"] = lower_bound
        result["strike_contribution_vix_near"] = strike_contribution_vix_near
        result["adj_vix_near"] = adj_vix_near
        result["norm_vix_near"] = norm_vix_near
        result["strike_contribution_vix_next"] = strike_contribution_vix_next
        result["adj_vix_next"] = adj_vix_next
        result["norm_vix_next"] = norm_vix_next
        result["strike_contribution_svix_near"] = strike_contribution_svix_near
        result["adj_svix_near"] = adj_svix_near
        result["norm_svix_near"] = norm_svix_near
        result["strike_contribution_svix_next"] = strike_contribution_svix_next
        result["adj_svix_next"] = adj_svix_next
        result["norm_svix_next"] = norm_svix_next
        result["size_near"] = len(result["final_options_near"])
        result["size_next"] = len(result["final_options_next"])
        result["has_negative_vix_component"] = (vix_near < 0) | (vix_next < 0)
        result["has_negative_svix_component"] = (svix_near < 0) | (svix_next < 0)

        # Add delta stats to result
        for k, v in delta_stats_near.items():
            result[f"{k}_near"] = v
        for k, v in delta_stats_next.items():
            result[f"{k}_next"] = v

        # Add strike contribution stats
        for k, v in stats_contribution_vix_near.items():
            result[f"{k}_vix_near"] = v
        for k, v in stats_contribution_vix_next.items():
            result[f"{k}_vix_next"] = v
        for k, v in stats_contribution_svix_near.items():
            result[f"{k}_svix_near"] = v
        for k, v in stats_contribution_svix_next.items():
            result[f"{k}_svix_next"] = v

        return result
