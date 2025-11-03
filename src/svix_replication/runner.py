import pandas as pd

from .utils.general import print_progress_bar
from .utils import CalculationNotPossible, SkipLogger
from .config import ReplicationConfig
from .single_term_pipeline import SingleTermPipeline


class PipelineRunner:
    """Orchestrates the calculation of all indices for the whole data range."""

    def __init__(
        self,
        config: ReplicationConfig,
        single_term_pipeline: SingleTermPipeline,
        dates: list[pd.Timestamp],
        terms_stock: bool = False,
    ):
        self.config = config
        self.single_term_pipeline = single_term_pipeline
        self.dates = dates
        self.skip_logger = SkipLogger()
        self.steps = self.single_term_pipeline._steps
        self.terms_stock_flag = terms_stock

        # Choose according term config
        term_map = (
            self.config.const_maturity_term_stock
            if self.terms_stock_flag
            else self.config.const_maturity_term_base
        )
        self.terms = sorted(term_map.values())

        self.cache = {term: None for term in self.terms}

    def run_all(self) -> pd.DataFrame:
        rows = []
        total = len(self.dates) * len(self.terms)
        count = 0
        max_term_width = max(len(str(t)) for t in self.terms)

        for date_idx, date in enumerate(self.dates, start=1):
            for term in self.terms:
                count += 1
                # Try to get as much as possible from the calculation
                result = self._run_pipeline_with_partial_results(date, term)

                rows.append(result)

                # update progress bar
                prefix = (
                    f"Iteration: {date_idx}/{len(self.dates)} | "
                    f"Term: {str(term).rjust(max_term_width)} | Date: {date.date()}"
                )
                print_progress_bar(count, total, prefix=prefix, suffix="Complete")

        return pd.DataFrame(rows)

    def _run_pipeline_with_partial_results(self, date: pd.Timestamp, term: int) -> dict:
        """
        Run the pipeline but capture partial results even if it fails partway through.
        Only VIX, SVIX, and lower_bound are filled from cache on failure.
        """
        result = {"date": date, "term": term, "cached": False}

        # Try to execute each step, capturing results as we go
        calculation_failed = False
        error_message = None

        for step in self.steps:
            bucket = step.__name__
            try:
                with self.single_term_pipeline.timing.timer(bucket):
                    result = step(result)
            except CalculationNotPossible as e:
                # Mark that calculation failed at this step
                calculation_failed = True
                error_message = str(e)
                self.skip_logger.log(
                    date, term, f"Failed at {bucket}: {str(e)}", severe=e.severe
                )
                break
            except Exception as e:
                # Handle any other unexpected errors
                calculation_failed = True
                error_message = f"Unexpected error at {bucket}: {str(e)}"
                self.skip_logger.log(date, term, error_message, severe=True)
                break

        if calculation_failed:
            # Add error info
            result["cached"] = True
            result["error"] = error_message

            # Only fill VIX, SVIX, and lower_bound from cache if available and missing
            if self.cache[term] is not None:
                if "vix" not in result or result["vix"] is None:
                    result["vix"] = self.cache[term]["vix"]
                if "svix" not in result or result["svix"] is None:
                    result["svix"] = self.cache[term]["svix"]
                if "lower_bound" not in result or result["lower_bound"] is None:
                    result["lower_bound"] = self.cache[term]["lower_bound"]
        else:
            # Successful calculation - update cache with the key index values
            self.cache[term] = {
                "vix": result.get("vix"),
                "svix": result.get("svix"),
                "lower_bound": result.get("lower_bound"),
            }

        # Format output according to the pipeline's output mode
        return self.single_term_pipeline._format_output(result)
