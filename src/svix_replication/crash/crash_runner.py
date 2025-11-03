import pandas as pd

from .crash_pipeline import CrashPipeline
from ..utils import print_progress_bar
from ..data_handling import DataPaths
from ..utils import CalculationNotPossible, SkipLogger
from ..config import ReplicationConfig


class CrashRunner:
    """Handles the crash probability calculation for the whole data range."""

    def __init__(
        self,
        config: ReplicationConfig,
        paths: DataPaths,
        df_svix: pd.DataFrame,
        dates: list[pd.Timestamp],
        terms: list[int] = None,
        delta: int = 0.8,
    ):
        self.config = config
        self.crash_pipeline = CrashPipeline(config, paths, df_svix, delta)
        self.dates = dates
        self.terms = terms or list(config.const_maturity_term_base.values())
        self.skip_logger = SkipLogger()
        self.cache = {term: None for term in self.terms}

    def run_all(self) -> pd.DataFrame:
        """Execute crash probability calculations only"""
        results = []

        for date in self.dates:
            for term in self.terms:
                try:
                    result = self.crash_pipeline.run_one_term(date, term)
                    self.cache[term] = result  # Update cache
                    results.append(
                        {
                            "date": date,
                            "term": term,
                            # Standard crash probabilities
                            "crash_prob_near": result["crash_prob_near"],
                            "crash_prob_next": result["crash_prob_next"],
                            "crash_prob_term": result["crash_prob_term"],
                            # NEW: Add spline crash probabilities
                            "crash_prob_spline_near": result["crash_prob_spline_near"],
                            "crash_prob_spline_next": result["crash_prob_spline_next"],
                            "crash_prob_spline_term": result["crash_prob_spline_term"],
                            # NEW: Add number of puts used
                            "num_puts_near": result["num_puts_near"],
                            "num_puts_next": result["num_puts_next"],
                            # Rest of existing fields...
                            "underlying_price": result["underlying_price"],
                            "put_price_near": result["put_price_near"],
                            "put_price_next": result["put_price_next"],
                            "underlying_price": result["underlying_price"],
                            "put_price_near": result["put_price_near"],
                            "put_price_next": result["put_price_next"],
                            "put_min_near": result["put_min_near"],
                            "put_min_next": result["put_min_next"],
                            "put_prime_near": result["put_prime_near"],
                            "put_prime_next": result["put_prime_next"],
                            "underlying_price_near": result["underlying_price_near"],
                            "underlying_price_next": result["underlying_price_next"],
                            "delta_strike_near": result["delta_strike_near"],
                            "delta_strike_next": result["delta_strike_next"],
                            "put_min_strike_near": result["put_min_strike_near"],
                            "put_min_strike_next": result["put_min_strike_next"],
                        }
                    )
                except CalculationNotPossible as e:
                    self._handle_error(date, term, e, results)

        return pd.DataFrame(results)

    def _handle_error(
        self, date: pd.Timestamp, term: int, error: Exception, results: list
    ):
        """Fallback to cached results if available"""
        if self.cache[term] is not None:
            results.append(
                {
                    "date": date,
                    "term": term,
                    "crash_prob_near": self.cache[term]["crash_prob_near"],
                    "crash_prob_next": self.cache[term]["crash_prob_next"],
                    "crash_prob_term": self.cache[term]["crash_prob_term"],
                    "underlying_price": self.cache[term]["underlying_price"],
                    "cached": True,
                    "error": str(error),
                }
            )
        else:
            self.skip_logger.log(date, term, str(error))
