from typing import Union, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from ..config import ReplicationConfig
from ..data_handling import DataLoader, DataPaths
from ..utils.validation import CalculationNotPossible, SkipLogger


class RiskFreeRate:
    """Compute continuous compounded risk-free rates from interpolated yield curves.

    Loads historical yield curves and provides methods to calculate the
    continuously compounded risk-free rate for given maturities and dates.
    """

    def __init__(self, config: ReplicationConfig, paths: DataPaths):
        """Initialize the RiskFreeRate calculator.

        Args:
            config (ReplicationConfig): Configuration parameters for curve building,
                including tolerance settings and day mappings.
            paths (DataPaths): File paths for input data required by DataLoader.
        """
        self.config = config
        self.paths = paths
        self.loader = DataLoader(config, paths)
        self.yield_curves: pd.DataFrame = self.loader._load_yield_curves()
        self._curve_cache: dict[
            pd.Timestamp,
            Tuple[
                np.ndarray, np.ndarray, CubicSpline, Tuple[float, float, float, float]
            ],
        ] = {}

    def calculate(
        self,
        exdate: Union[str, pd.Timestamp, Sequence[Union[str, pd.Timestamp]]],
        date: Union[str, pd.Timestamp],
    ) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
        """Calculate the continuously compounded risk-free rate(s) for given maturity date(s).

        Performs interpolation or extrapolation on the yield curve to find the
        bond-equivalent yield, converts it to an annual percentage yield (APY),
        and then to a continuously compounded rate.

        Args:
            exdate (Union[str, pd.Timestamp, Sequence[Union[str, pd.Timestamp]]]): Maturity date or sequence of dates for which to compute rates.
            date: Valuation date on which to reference the yield curve.

        Raises:
            CalculationNotPossible: If any exdate is on or before the valuation date,
                or if interpolation requires >2 points but <3 tenors are available.

        Returns:
            A tuple of (rate, days_to_maturity):
            - rate: single float or numpy array of continuous rates.
            - days_to_maturity: corresponding days until maturity as float or array.
        """
        date = pd.to_datetime(date)
        exdate_vector = pd.to_datetime(exdate)

        # Get array of days to maturity
        delta = pd.to_datetime(exdate_vector) - pd.to_datetime(date)
        days_to_maturity_arr = delta / np.timedelta64(1, "D")
        days_to_maturity_arr = np.atleast_1d(days_to_maturity_arr)

        if (days_to_maturity_arr <= 0).any():
            reason = "Date > Exdate"
            raise CalculationNotPossible(reason, severe=False)

        tenors, rates, spline, (m_low, b_low, m_up, b_up) = self._get_curve(date)

        # Case 1: If days to maturity match a term structure exctly (+- 0.5 days) the corresponding BEY is taken
        diffs = np.abs(days_to_maturity_arr[:, None] - tenors[None, :])
        hit = diffs < self.config.tol_days
        bey = np.where(
            hit.any(axis=1), rates[np.argmax(hit, axis=1)], spline(days_to_maturity_arr)
        )

        # Interpolation bounds
        idx = np.clip(
            np.searchsorted(tenors, days_to_maturity_arr, side="right") - 1,
            0,
            len(tenors) - 2,
        )
        lower_int = np.minimum(rates[idx], rates[idx + 1])
        upper_int = np.maximum(rates[idx], rates[idx + 1])

        # Extrapolation bounds
        lower_ex = m_low * days_to_maturity_arr + b_low
        upper_ex = m_up * days_to_maturity_arr + b_up

        # Check if extrapolation is needed
        use_ex = days_to_maturity_arr < tenors[0]
        lower = np.where(use_ex, lower_ex, lower_int)
        upper = np.where(use_ex, upper_ex, upper_int)

        bey_bounded = np.clip(bey, lower, upper)

        # Convert to decimals
        bey_dec = bey_bounded / 100.0

        # Continously compounded and annualized rate
        apy = (1 + bey_dec / 2) ** 2 - 1
        continous_rate = np.log1p(apy)

        continous_rates_arr = np.atleast_1d(continous_rate)
        if continous_rates_arr.size == 1:
            return float(continous_rates_arr[0]), float(days_to_maturity_arr[0])
        return continous_rates_arr, days_to_maturity_arr

    def _get_curve(
        self, date: pd.Timestamp
    ) -> Tuple[np.ndarray, np.ndarray, CubicSpline, Tuple[float, float, float, float]]:
        """Retrieve or build and cache the spline curve for a given date.

        Args:
            date: Valuation date to retrieve the yield curve.

        Returns:
            A tuple of (tenors, rates, spline, bounds):
            - tenors: array of days to maturity.
            - rates: array of bond-equivalent yields (%).
            - spline: natural cubic spline interpolator.
            - bounds: coefficients for short/long term extrapolation.
        """
        if date not in self._curve_cache:
            self._curve_cache[date] = self._build_curve(date)
        return self._curve_cache[date]

    def _build_curve(
        self, date: pd.Timestamp
    ) -> Tuple[np.ndarray, np.ndarray, CubicSpline, Tuple[float, float, float, float]]:
        """Build a new cubic spline curve from historical yield data for a given date.

        Selects the most recent available yield curve on or before the date,
        extracts at least three tenors for interpolation, and computes linear
        bounds for extrapolation at the short end.

        Args:
            date: Valuation date to build the yield curve.

        Raises:
            CalculationNotPossible: If fewer than three tenors are available.

        Returns:
            A tuple of (tenors, rates, spline, bounds) as in _get_curve.
        """
        yc = self.yield_curves
        if date in yc.index:
            row = yc.loc[date]
        else:
            yc_clean = yc.dropna(how="all")
            available_dates = yc_clean.index[yc_clean.index <= date]
            if len(available_dates) == 0:
                raise CalculationNotPossible(
                    f"No data available before {date}", severe=False
                )

            fallback_date = available_dates.max()
            row = yc_clean.loc[fallback_date]

        row = row.dropna()

        items = [
            (self.config.cboe_days_mapping[col], rate)
            for col, rate in row.items()
            if col in self.config.cboe_days_mapping
        ]
        if len(items) < 3:
            raise CalculationNotPossible(f"Need ≥3 tenors for {date}", severe=False)

        tenors, rates = zip(*items)
        tenors = np.array(tenors, dtype=float)
        rates = np.array(rates, dtype=float)

        spline = CubicSpline(tenors, rates, bc_type="natural")

        # Extrapolation: slopes/intercepts for short-end extrapolation (Cboe bounds)
        tenor_1, rate_1 = tenors[0], rates[0]
        mask_low = (tenors > tenor_1) & (rates >= rate_1)
        m_low = (
            ((rates[mask_low][0] - rate_1) / (tenors[mask_low][0] - tenor_1))
            if mask_low.any()
            else 0.0
        )
        bound_low = rate_1 - m_low * tenor_1

        # Calculate the higher bound for extrapolation
        mask_up = (tenors > tenor_1) & (rates <= rate_1)
        m_up = (
            ((rates[mask_up][0] - rate_1) / (tenors[mask_up][0] - tenor_1))
            if mask_up.any()
            else 0.0
        )
        bound_up = rate_1 - m_up * tenor_1

        bounds = (m_low, bound_low, m_up, bound_up)
        return tenors, rates, spline, bounds


# --------------- Ausprobieren? ---------------
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Union, Sequence, Tuple, Optional
import warnings


def nelson_siegel_yield(
    maturity: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float
) -> np.ndarray:
    """
    Calculate Nelson-Siegel yield curve.

    Args:
        maturity: Time to maturity (in years or consistent units with tau)
        beta0: Long-term level parameter
        beta1: Short-term component parameter
        beta2: Medium-term (curvature) component parameter
        tau: Time decay parameter

    Returns:
        Yield rates according to Nelson-Siegel formula
    """
    # Avoid division by zero
    maturity = np.maximum(maturity, 1e-10)

    # Nelson-Siegel formula
    term1 = beta0
    term2 = (beta1 + beta2) * (1 - np.exp(-maturity / tau)) / (maturity / tau)
    term3 = beta2 * np.exp(-maturity / tau)

    return term1 + term2 - term3


def fit_nelson_siegel(
    maturities: np.ndarray, yields: np.ndarray, initial_tau: float = 1.0
) -> Tuple[float, float, float, float, dict]:
    """
    Fit Nelson-Siegel parameters to yield curve data.

    Args:
        maturities: Array of maturities (in years)
        yields: Array of corresponding yields (in decimal form)
        initial_tau: Initial guess for tau parameter

    Returns:
        Tuple of (beta0, beta1, beta2, tau, fit_info)
    """

    def objective(params):
        beta0, beta1, beta2, tau = params
        if tau <= 0:  # Ensure tau is positive
            return 1e10

        predicted = nelson_siegel_yield(maturities, beta0, beta1, beta2, tau)
        mse = np.mean((yields - predicted) ** 2)
        return mse

    # Initial parameter guesses
    long_term_yield = yields[-1] if len(yields) > 0 else 0.05
    short_term_yield = yields[0] if len(yields) > 0 else 0.05

    initial_params = [
        long_term_yield,  # beta0
        short_term_yield - long_term_yield,  # beta1
        0.0,  # beta2
        initial_tau,  # tau
    ]

    # Parameter bounds: beta0, beta1, beta2 can be negative, tau must be positive
    bounds = [
        (-1.0, 1.0),  # beta0
        (-1.0, 1.0),  # beta1
        (-1.0, 1.0),  # beta2
        (0.01, 10.0),  # tau
    ]

    # Try multiple starting points for tau to avoid local minima
    best_result = None
    best_mse = float("inf")

    tau_starts = [0.5, 1.0, 2.0, 5.0]

    for tau_start in tau_starts:
        initial_params[3] = tau_start

        try:
            result = minimize(
                objective,
                initial_params,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000},
            )

            if result.success and result.fun < best_mse:
                best_mse = result.fun
                best_result = result

        except Exception as e:
            continue

    if best_result is None or not best_result.success:
        warnings.warn("Nelson-Siegel optimization failed, using fallback parameters")
        # Fallback to simple estimates
        beta0 = long_term_yield
        beta1 = short_term_yield - long_term_yield
        beta2 = 0.0
        tau = 1.0
    else:
        beta0, beta1, beta2, tau = best_result.x

    # Calculate fit statistics
    predicted = nelson_siegel_yield(maturities, beta0, beta1, beta2, tau)
    rmse = np.sqrt(np.mean((yields - predicted) ** 2))
    r_squared = 1 - np.sum((yields - predicted) ** 2) / np.sum(
        (yields - np.mean(yields)) ** 2
    )

    fit_info = {
        "rmse": rmse,
        "r_squared": r_squared,
        "n_observations": len(yields),
        "predicted_yields": predicted,
    }

    return beta0, beta1, beta2, tau, fit_info


# Add these methods to your RiskFreeRate class:


def _fit_nelson_siegel_curve(
    self, date: pd.Timestamp
) -> Tuple[float, float, float, float, dict]:
    """
    Fit Nelson-Siegel model to yield curve data for a given date.

    Args:
        date: Valuation date to fit the yield curve

    Returns:
        Tuple of (beta0, beta1, beta2, tau, fit_info)
    """
    yc = self.yield_curves
    if date in yc.index:
        row = yc.loc[date]
    else:
        yc_clean = yc.dropna(how="all")
        available_dates = yc_clean.index[yc_clean.index <= date]
        if len(available_dates) == 0:
            raise CalculationNotPossible(
                f"No data available before {date}", severe=False
            )
        fallback_date = available_dates.max()
        row = yc_clean.loc[fallback_date]

    row = row.dropna()

    # Extract maturities and yields
    items = [
        (self.config.cboe_days_mapping[col], rate)
        for col, rate in row.items()
        if col in self.config.cboe_days_mapping
    ]

    if len(items) < 3:
        raise CalculationNotPossible(f"Need ≥3 tenors for {date}", severe=False)

    tenors, rates = zip(*items)
    maturities_days = np.array(tenors, dtype=float)
    yields_percent = np.array(rates, dtype=float)

    # Convert to years for Nelson-Siegel (more standard)
    maturities_years = maturities_days / 365.25
    yields_decimal = yields_percent / 100.0

    # Fit Nelson-Siegel model
    beta0, beta1, beta2, tau, fit_info = fit_nelson_siegel(
        maturities_years, yields_decimal
    )

    return beta0, beta1, beta2, tau, fit_info


def calculate_nelson_siegel(
    self,
    exdate: Union[str, pd.Timestamp, Sequence[Union[str, pd.Timestamp]]],
    date: Union[str, pd.Timestamp],
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray], dict]:
    """
    Calculate continuously compounded risk-free rate using Nelson-Siegel methodology.

    Args:
        exdate: Maturity date or sequence of dates for which to compute rates
        date: Valuation date on which to reference the yield curve

    Returns:
        Tuple of (rate, days_to_maturity, model_info):
        - rate: single float or numpy array of continuous rates
        - days_to_maturity: corresponding days until maturity as float or array
        - model_info: dictionary with Nelson-Siegel parameters and fit statistics
    """
    date = pd.to_datetime(date)
    exdate_vector = pd.to_datetime(exdate)

    # Calculate days to maturity
    delta = pd.to_datetime(exdate_vector) - pd.to_datetime(date)
    days_to_maturity_arr = delta / np.timedelta64(1, "D")
    days_to_maturity_arr = np.atleast_1d(days_to_maturity_arr)

    if (days_to_maturity_arr <= 0).any():
        reason = "Date > Exdate"
        raise CalculationNotPossible(reason, severe=False)

    # Fit Nelson-Siegel model
    beta0, beta1, beta2, tau, fit_info = self._fit_nelson_siegel_curve(date)

    # Convert days to years for Nelson-Siegel calculation
    maturities_years = days_to_maturity_arr / 365.25

    # Calculate bond equivalent yields using Nelson-Siegel
    bey_decimal = nelson_siegel_yield(maturities_years, beta0, beta1, beta2, tau)

    # Convert to continuously compounded rates (same as your existing method)
    apy = (1 + bey_decimal / 2) ** 2 - 1
    continuous_rate = np.log1p(apy)

    continuous_rates_arr = np.atleast_1d(continuous_rate)

    # Prepare model info
    model_info = {
        "method": "nelson_siegel",
        "beta0": beta0,
        "beta1": beta1,
        "beta2": beta2,
        "tau": tau,
        "fit_rmse": fit_info["rmse"],
        "fit_r_squared": fit_info["r_squared"],
        "n_observations": fit_info["n_observations"],
    }

    if continuous_rates_arr.size == 1:
        return (
            float(continuous_rates_arr[0]),
            float(days_to_maturity_arr[0]),
            model_info,
        )
    return continuous_rates_arr, days_to_maturity_arr, model_info


# Optional: Add a comparison method
def compare_methods(
    self,
    exdate: Union[str, pd.Timestamp, Sequence[Union[str, pd.Timestamp]]],
    date: Union[str, pd.Timestamp],
) -> dict:
    """
    Compare results from cubic spline and Nelson-Siegel methods.

    Returns:
        Dictionary with results from both methods
    """
    try:
        # Cubic spline (your existing method)
        cs_rate, cs_days = self.calculate(exdate, date)
        cs_success = True
        cs_error = None
    except Exception as e:
        cs_rate, cs_days = None, None
        cs_success = False
        cs_error = str(e)

    try:
        # Nelson-Siegel method
        ns_rate, ns_days, ns_info = self.calculate_nelson_siegel(exdate, date)
        ns_success = True
        ns_error = None
    except Exception as e:
        ns_rate, ns_days, ns_info = None, None, {}
        ns_success = False
        ns_error = str(e)

    return {
        "cubic_spline": {
            "rate": cs_rate,
            "days_to_maturity": cs_days,
            "success": cs_success,
            "error": cs_error,
        },
        "nelson_siegel": {
            "rate": ns_rate,
            "days_to_maturity": ns_days,
            "model_info": ns_info,
            "success": ns_success,
            "error": ns_error,
        },
    }
