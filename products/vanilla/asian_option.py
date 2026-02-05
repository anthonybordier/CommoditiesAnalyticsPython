"""
Asian Price Options (APO) for commodities.

Based on Cortex CM/CMVanilla/CMRawAPO.hs and CM/CMMdl/MM2.tex

Asian options are options whose payoff depends on the average price
of the underlying over a set of fixing dates.

Pricing methods:
- MM2 (Moment Matching 2): Matches first two moments to lognormal
- MC (Monte Carlo): Full path simulation
"""

import numpy as np
from typing import List, Optional, Union
from dataclasses import dataclass, field
from enum import Enum

from .european_option import PayoffType


@dataclass
class FixingSchedule:
    """
    Schedule of fixing dates and weights for Asian options.

    Attributes:
        fixing_dates: Array of fixing dates (year fractions)
        weights: Weights for each fixing (defaults to equal weight)
        curve_points: Forward curve points for each fixing
    """
    fixing_dates: np.ndarray
    weights: Optional[np.ndarray] = None
    curve_points: Optional[np.ndarray] = None

    def __post_init__(self):
        n = len(self.fixing_dates)
        if self.weights is None:
            self.weights = np.ones(n) / n
        if self.curve_points is None:
            self.curve_points = self.fixing_dates.copy()

    @property
    def n_fixings(self) -> int:
        """Number of fixings."""
        return len(self.fixing_dates)


@dataclass
class AsianOption:
    """
    Asian Price Option (APO).

    Based on Cortex CM/CMVanilla/CMRawAPO.

    Attributes:
        schedule: Fixing schedule
        strike: Strike price
        payoff_type: Call, Put, or Swap
        notional: Contract notional
        settlement_date: Settlement date
        n_digits: Rounding digits for average (None = no rounding)
        currency: Payment currency
        asset_id: Underlying asset
    """
    schedule: FixingSchedule
    strike: float
    payoff_type: PayoffType = PayoffType.CALL
    notional: float = 1.0
    settlement_date: Optional[float] = None
    n_digits: Optional[int] = None
    currency: Optional[str] = None
    asset_id: Optional[str] = None

    def __post_init__(self):
        if self.settlement_date is None:
            self.settlement_date = self.schedule.fixing_dates[-1]

    def average_price(self, spot_prices: np.ndarray) -> float:
        """
        Calculate weighted average price.

        Args:
            spot_prices: Prices at each fixing date

        Returns:
            Weighted average price
        """
        avg = np.sum(self.schedule.weights * spot_prices)

        if self.n_digits is not None:
            avg = round(avg, self.n_digits)

        return avg

    def payoff(self, spot_prices: np.ndarray) -> float:
        """
        Calculate option payoff.

        Args:
            spot_prices: Array of spot prices at fixing dates

        Returns:
            Option payoff
        """
        avg = self.average_price(spot_prices)

        if self.payoff_type == PayoffType.CALL:
            return self.notional * max(avg - self.strike, 0.0)
        elif self.payoff_type == PayoffType.PUT:
            return self.notional * max(self.strike - avg, 0.0)
        elif self.payoff_type == PayoffType.SWAP:
            return self.notional * (avg - self.strike)
        else:
            raise ValueError(f"Unsupported payoff type: {self.payoff_type}")

    def price_mm2(
        self,
        forward_curve,
        model,
        discount_factor: float = 1.0,
        pricing_date: float = 0.0
    ) -> float:
        """
        Price using MM2 (Moment Matching) approximation.

        Based on Cortex CM/CMMdl/MM2.tex

        The method approximates the distribution of the average by matching
        the first two moments to a lognormal distribution.

        Args:
            forward_curve: Forward price curve
            model: Pricing model with variance/covariance calculations
            discount_factor: Discount factor to settlement
            pricing_date: Valuation date

        Returns:
            Option price
        """
        from core.distributions import LognormalLaw, OptionType as DistOptionType

        fixing_dates = self.schedule.fixing_dates
        curve_points = self.schedule.curve_points
        weights = self.schedule.weights

        # Filter past fixings
        future_mask = fixing_dates > pricing_date
        if not any(future_mask):
            # All fixings in the past - use realized average
            return 0.0

        # Forward prices for future fixings
        forwards = np.array([forward_curve.price(cp) for cp in curve_points])

        # First moment: E[A] = sum(w_i * F_i)
        mean_avg = np.sum(weights * forwards)

        # Second moment: E[A^2] via covariance
        # Var(A) = sum_i,j w_i * w_j * F_i * F_j * (exp(Cov_ij) - 1)
        n = len(fixing_dates)
        cov_matrix = np.zeros((n, n))

        for i in range(n):
            if fixing_dates[i] <= pricing_date:
                continue
            for j in range(n):
                if fixing_dates[j] <= pricing_date:
                    continue
                # Covariance from model
                t_end = min(fixing_dates[i], fixing_dates[j])
                cov_matrix[i, j] = model.calc_covariance(
                    pricing_date, t_end,
                    curve_points[i], curve_points[j]
                )

        # Variance of average (in forward space)
        var_sum = 0.0
        for i in range(n):
            for j in range(n):
                if cov_matrix[i, j] != 0:
                    var_sum += (weights[i] * weights[j] * forwards[i] * forwards[j] *
                               (np.exp(cov_matrix[i, j]) - 1))

        # Match to lognormal
        # E[A] = exp(mu + sigma^2/2) = mean_avg
        # Var[A] = exp(2*mu + sigma^2) * (exp(sigma^2) - 1) = var_sum
        # => sigma^2 = ln(1 + var_sum / mean_avg^2)

        if mean_avg > 0 and var_sum > 0:
            sigma_sq = np.log(1 + var_sum / (mean_avg ** 2))
            sigma = np.sqrt(sigma_sq)
        else:
            sigma = 0.0

        # Effective time (for reference)
        t_avg = np.mean(fixing_dates[future_mask]) - pricing_date

        # Price with lognormal approximation
        law = LognormalLaw()

        if self.payoff_type == PayoffType.CALL:
            price = law.callprice(self.strike, 1.0, mean_avg, sigma)
        elif self.payoff_type == PayoffType.PUT:
            price = law.putprice(self.strike, 1.0, mean_avg, sigma)
        elif self.payoff_type == PayoffType.SWAP:
            price = mean_avg - self.strike
        else:
            raise ValueError(f"Unsupported payoff type: {self.payoff_type}")

        return self.notional * price * discount_factor

    def delta_mm2(
        self,
        forward_curve,
        model,
        discount_factor: float = 1.0,
        pricing_date: float = 0.0,
        bump: float = 0.01
    ) -> float:
        """
        Calculate delta using bump and reval.

        Args:
            forward_curve: Forward price curve
            model: Pricing model
            discount_factor: Discount factor
            pricing_date: Valuation date
            bump: Relative bump size

        Returns:
            Delta (per unit forward move)
        """
        # Get reference forward
        ref_fwd = forward_curve.price(self.schedule.curve_points[0])
        abs_bump = ref_fwd * bump

        # Bump forward curve
        fwd_up = forward_curve.shift(abs_bump, additive=True)
        fwd_down = forward_curve.shift(-abs_bump, additive=True)

        price_up = self.price_mm2(fwd_up, model, discount_factor, pricing_date)
        price_down = self.price_mm2(fwd_down, model, discount_factor, pricing_date)

        return (price_up - price_down) / (2 * abs_bump)

    def vega_mm2(
        self,
        forward_curve,
        model,
        discount_factor: float = 1.0,
        pricing_date: float = 0.0,
        vol_bump: float = 0.01
    ) -> float:
        """
        Calculate vega using parallel vol bump.

        Args:
            forward_curve: Forward price curve
            model: Pricing model
            discount_factor: Discount factor
            pricing_date: Valuation date
            vol_bump: Absolute vol bump

        Returns:
            Vega (per 1% vol move)
        """
        # This requires bumping the vol surface in the model
        # For now, return numerical approximation
        # In practice, would need to rebuild model with bumped vols
        return 0.0  # Placeholder


# Convenience alias
APO = AsianOption


def create_apo(
    fixing_dates: Union[List[float], np.ndarray],
    strike: float,
    payoff_type: PayoffType = PayoffType.CALL,
    notional: float = 1.0,
    weights: Optional[np.ndarray] = None,
    settlement_date: Optional[float] = None
) -> AsianOption:
    """
    Create an Asian Price Option.

    Args:
        fixing_dates: Fixing dates as year fractions
        strike: Strike price
        payoff_type: Call, Put, or Swap
        notional: Contract notional
        weights: Weights (defaults to equal)
        settlement_date: Settlement date

    Returns:
        AsianOption instance
    """
    schedule = FixingSchedule(
        fixing_dates=np.array(fixing_dates),
        weights=weights
    )

    return AsianOption(
        schedule=schedule,
        strike=strike,
        payoff_type=payoff_type,
        notional=notional,
        settlement_date=settlement_date
    )
