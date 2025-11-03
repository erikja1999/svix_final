import pandas as pd

from .helper_calcs import IndexHelper
from .vix import VIXCalculator
from .svix import SVIXCalculator


class IndicesPipeline:
    """Orchestrate VIX, SVIX and lower‐bound computations."""

    def __init__(self):
        self.helper = IndexHelper()
        self.vix = VIXCalculator()
        self.svix = SVIXCalculator()

    def calculate_indices(
        self,
        df_near: pd.DataFrame,
        df_next: pd.DataFrame,
        minutes_near: float,
        minutes_next: float,
        time_to_maturity_near: float,
        time_to_maturity_next: float,
        time_to_maturity_term: float,
        forward_price_near: float,
        forward_price_next: float,
        zero_strike_near: float,
        zero_strike_next: float,
        risk_free_rate_near: float,
        risk_free_rate_next: float,
        risk_free_rate_term: float,
        minutes_term: float,
    ) -> tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        dict,
        dict,
        dict,
        dict,
        dict,
        dict,
    ]:
        """Compute VIX, SVIX and lower bound from two option series.

        Args:
            df_near (pd.DataFrame): Near‐term option data.
            df_next (pd.DataFrame): Next‐term option data.
            minutes_near (float): Minutes until near expiry.
            minutes_next (float): Minutes until next expiry.
            time_to_maturity_near (float): Near‐term time to maturity.
            time_to_maturity_next (float): Next‐term time to maturity.
            time_to_maturity_term (float): Interpolation horizon maturity.
            forward_price_near (float): Near‐term forward price.
            forward_price_next (float): Next‐term forward price.
            zero_strike_near (float): Near‐term zero‐strike level.
            zero_strike_next (float): Next‐term zero‐strike level.
            risk_free_rate_near (float): Near‐term risk‐free rate.
            risk_free_rate_next (float): Next‐term risk‐free rate.
            risk_free_rate_term (float): Term risk‐free rate.
            minutes_term (float): Minutes for interpolation term.

        Returns:
            tuple[float, ...]:
                vix_final, svix_final, lower_bound,
                adj_vix_near, norm_vix_near,
                adj_vix_next, norm_vix_next,
                adj_svix_near, norm_svix_near,
                adj_svix_next, norm_svix_next
        """

        # Strike deltas
        df_near_delta = self.helper._calculate_strike_delta(df=df_near)
        df_next_delta = self.helper._calculate_strike_delta(df=df_next)

        # Strike delta validation
        delta_stats_near = self.helper._descriptive_delta_stats(df_near_delta)
        delta_stats_next = self.helper._descriptive_delta_stats(df_next_delta)

        # VIX
        (
            vix_near,
            adj_vix_near,
            norm_vix_near,
            strike_contribution_vix_near,
            stats_contribution_vix_near,
        ) = self.vix.single_term_vix(
            df=df_near_delta,
            time_to_maturity=time_to_maturity_near,
            forward_price=forward_price_near,
            zero_strike=zero_strike_near,
            risk_free_rate=risk_free_rate_near,
        )
        (
            vix_next,
            adj_vix_next,
            norm_vix_next,
            strike_contribution_vix_next,
            stats_contribution_vix_next,
        ) = self.vix.single_term_vix(
            df=df_next_delta,
            time_to_maturity=time_to_maturity_next,
            forward_price=forward_price_next,
            zero_strike=zero_strike_next,
            risk_free_rate=risk_free_rate_next,
        )
        vix_final = self.helper._interpolate_terms(
            minutes_near=minutes_near,
            minutes_next=minutes_next,
            minutes_term=minutes_term,
            vol_near=vix_near,
            vol_next=vix_next,
            time_to_maturity_near=time_to_maturity_near,
            time_to_maturity_next=time_to_maturity_next,
        )

        # SVIX
        (
            svix_near,
            adj_svix_near,
            norm_svix_near,
            strike_contribution_svix_near,
            stats_contribution_svix_near,
        ) = self.svix.single_term_svix(
            df=df_near_delta,
            time_to_maturity=time_to_maturity_near,
            forward_price=forward_price_near,
            zero_strike=zero_strike_near,
            risk_free_rate=risk_free_rate_near,
        )
        (
            svix_next,
            adj_svix_next,
            norm_svix_next,
            strike_contribution_svix_next,
            stats_contribution_svix_next,
        ) = self.svix.single_term_svix(
            df=df_next_delta,
            time_to_maturity=time_to_maturity_next,
            forward_price=forward_price_next,
            zero_strike=zero_strike_next,
            risk_free_rate=risk_free_rate_next,
        )
        svix_final = self.helper._interpolate_terms(
            minutes_near=minutes_near,
            minutes_next=minutes_next,
            minutes_term=minutes_term,
            vol_near=svix_near,
            vol_next=svix_next,
            time_to_maturity_near=time_to_maturity_near,
            time_to_maturity_next=time_to_maturity_next,
        )
        lower_bound = self.helper._lower_bound(
            svix_final=svix_final,
            risk_free_rate_term=risk_free_rate_term,
            time_to_maturity_term=time_to_maturity_term,
        )

        return (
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
        )
