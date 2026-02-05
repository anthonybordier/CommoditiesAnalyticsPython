"""
Greek calculations for commodities derivatives.

Based on Cortex Finance/Analytic concepts and CM/CMPrc Greek calculations.

Greeks are computed using finite difference (bump and reval) method.
"""

import numpy as np
from typing import Callable, Dict, Any, Optional
from dataclasses import dataclass


@dataclass
class GreekResults:
    """
    Container for Greek calculation results.

    Attributes:
        price: Base price
        delta: Price sensitivity to forward (per unit move)
        gamma: Second derivative to forward (scaled by 1% spot move)
        vega: Sensitivity to 1% vol move
        theta: 1-day time decay
        rho: Sensitivity to 1% rate move
    """
    price: float
    delta: float = 0.0
    gamma: float = 0.0
    vega: float = 0.0
    theta: float = 0.0
    rho: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "price": self.price,
            "delta": self.delta,
            "gamma": self.gamma,
            "vega": self.vega,
            "theta": self.theta,
            "rho": self.rho
        }


class GreekCalculator:
    """
    Calculator for option Greeks using bump and reval.

    Based on Cortex CM/CMPrc Greek calculation methodology.
    """

    DEFAULT_DELTA_BUMP = 0.01   # 1% forward bump
    DEFAULT_VOL_BUMP = 0.01    # 1% absolute vol bump
    DEFAULT_RATE_BUMP = 0.0001  # 1bp rate bump
    DEFAULT_TIME_BUMP = 1/365   # 1 day

    def __init__(
        self,
        delta_bump: float = DEFAULT_DELTA_BUMP,
        vol_bump: float = DEFAULT_VOL_BUMP,
        rate_bump: float = DEFAULT_RATE_BUMP,
        time_bump: float = DEFAULT_TIME_BUMP
    ):
        """
        Initialize Greek calculator.

        Args:
            delta_bump: Relative forward bump for delta/gamma
            vol_bump: Absolute vol bump for vega
            rate_bump: Absolute rate bump for rho
            time_bump: Time bump for theta (in years)
        """
        self.delta_bump = delta_bump
        self.vol_bump = vol_bump
        self.rate_bump = rate_bump
        self.time_bump = time_bump

    def calculate_all(
        self,
        pricer: Callable,
        market,
        discount_curve,
        pricing_date: float
    ) -> GreekResults:
        """
        Calculate all Greeks for a product.

        Args:
            pricer: Pricing function that takes (market, discount_curve, pricing_date)
            market: Market data (CMMarket)
            discount_curve: Discount curve
            pricing_date: Valuation date

        Returns:
            GreekResults with all Greeks
        """
        # Base price
        base_price = pricer(market, discount_curve, pricing_date)

        # Get reference spot for scaling
        spot = market.get_forward(pricing_date)
        abs_bump = spot * self.delta_bump

        # Delta and Gamma (forward bump)
        mkt_up = market.shift_forward(abs_bump, additive=True)
        mkt_down = market.shift_forward(-abs_bump, additive=True)

        price_up = pricer(mkt_up, discount_curve, pricing_date)
        price_down = pricer(mkt_down, discount_curve, pricing_date)

        delta = (price_up - price_down) / (2 * abs_bump)
        gamma = (price_up + price_down - 2 * base_price) / (abs_bump ** 2) * spot * 0.01

        # Vega (vol bump)
        if market.has_vol():
            mkt_vol_up = market.shift_vol(self.vol_bump, additive=True)
            mkt_vol_down = market.shift_vol(-self.vol_bump, additive=True)

            price_vol_up = pricer(mkt_vol_up, discount_curve, pricing_date)
            price_vol_down = pricer(mkt_vol_down, discount_curve, pricing_date)

            vega = (price_vol_up - price_vol_down) / 2 / 100  # Per 1% vol
        else:
            vega = 0.0

        # Theta (time decay)
        new_date = pricing_date + self.time_bump
        mkt_t1 = market.change_pricing_date(new_date)

        price_t1 = pricer(mkt_t1, discount_curve, new_date)
        theta = price_t1 - base_price

        # Rho (rate sensitivity)
        dc_up = discount_curve.shift(self.rate_bump)
        dc_down = discount_curve.shift(-self.rate_bump)

        price_rho_up = pricer(market, dc_up, pricing_date)
        price_rho_down = pricer(market, dc_down, pricing_date)

        rho = (price_rho_up - price_rho_down) / 2 / 100  # Per 1% rate

        return GreekResults(
            price=base_price,
            delta=delta,
            gamma=gamma,
            vega=vega,
            theta=theta,
            rho=rho
        )

    def calculate_delta(
        self,
        pricer: Callable,
        market,
        discount_curve,
        pricing_date: float
    ) -> float:
        """
        Calculate delta only.

        Args:
            pricer: Pricing function
            market: Market data
            discount_curve: Discount curve
            pricing_date: Valuation date

        Returns:
            Delta value
        """
        spot = market.get_forward(pricing_date)
        abs_bump = spot * self.delta_bump

        mkt_up = market.shift_forward(abs_bump, additive=True)
        mkt_down = market.shift_forward(-abs_bump, additive=True)

        price_up = pricer(mkt_up, discount_curve, pricing_date)
        price_down = pricer(mkt_down, discount_curve, pricing_date)

        return (price_up - price_down) / (2 * abs_bump)

    def calculate_gamma(
        self,
        pricer: Callable,
        market,
        discount_curve,
        pricing_date: float
    ) -> float:
        """
        Calculate gamma only.

        Args:
            pricer: Pricing function
            market: Market data
            discount_curve: Discount curve
            pricing_date: Valuation date

        Returns:
            Gamma value (scaled by 1% spot move)
        """
        base_price = pricer(market, discount_curve, pricing_date)

        spot = market.get_forward(pricing_date)
        abs_bump = spot * self.delta_bump

        mkt_up = market.shift_forward(abs_bump, additive=True)
        mkt_down = market.shift_forward(-abs_bump, additive=True)

        price_up = pricer(mkt_up, discount_curve, pricing_date)
        price_down = pricer(mkt_down, discount_curve, pricing_date)

        gamma = (price_up + price_down - 2 * base_price) / (abs_bump ** 2)
        return gamma * spot * 0.01

    def calculate_vega(
        self,
        pricer: Callable,
        market,
        discount_curve,
        pricing_date: float
    ) -> float:
        """
        Calculate vega only.

        Args:
            pricer: Pricing function
            market: Market data
            discount_curve: Discount curve
            pricing_date: Valuation date

        Returns:
            Vega value (per 1% vol move)
        """
        if not market.has_vol():
            return 0.0

        mkt_vol_up = market.shift_vol(self.vol_bump, additive=True)
        mkt_vol_down = market.shift_vol(-self.vol_bump, additive=True)

        price_vol_up = pricer(mkt_vol_up, discount_curve, pricing_date)
        price_vol_down = pricer(mkt_vol_down, discount_curve, pricing_date)

        return (price_vol_up - price_vol_down) / 2 / 100


def calculate_black_greeks(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    is_call: bool = True,
    discount_factor: float = 1.0
) -> GreekResults:
    """
    Calculate Greeks for European option using Black-76 formulas.

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility
        time: Time to expiry
        is_call: True for call, False for put
        discount_factor: Discount factor

    Returns:
        GreekResults with analytical Greeks
    """
    from scipy.stats import norm

    if time <= 0 or vol <= 0:
        # At or past expiry
        if is_call:
            price = max(forward - strike, 0) * discount_factor
            delta = discount_factor if forward > strike else 0.0
        else:
            price = max(strike - forward, 0) * discount_factor
            delta = -discount_factor if forward < strike else 0.0
        return GreekResults(price=price, delta=delta)

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    n_d1 = norm.cdf(d1)
    n_d2 = norm.cdf(d2)
    phi_d1 = norm.pdf(d1)

    if is_call:
        price = discount_factor * (forward * n_d1 - strike * n_d2)
        delta = discount_factor * n_d1
    else:
        price = discount_factor * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))
        delta = -discount_factor * norm.cdf(-d1)

    # Gamma (same for call and put)
    gamma = discount_factor * phi_d1 / (forward * vol * sqrt_t)

    # Vega (same for call and put)
    vega = discount_factor * forward * sqrt_t * phi_d1 / 100  # Per 1%

    # Theta (per day)
    theta_part1 = -forward * phi_d1 * vol / (2 * sqrt_t)
    if is_call:
        theta = discount_factor * theta_part1 / 365
    else:
        theta = discount_factor * theta_part1 / 365

    return GreekResults(
        price=price,
        delta=delta,
        gamma=gamma * forward * 0.01,  # Scale for 1% move
        vega=vega,
        theta=theta
    )
