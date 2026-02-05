"""
European option pricing using Black-76 model.

Based on Cortex CM/CMVanilla European option pricing and Finance/Law/BasicLaws.cpp.

Black-76 Model:
    The underlying forward follows: dF/F = sigma * dW
    Call = DF * [F*N(d1) - K*N(d2)]
    Put  = DF * [K*N(-d2) - F*N(-d1)]

    where:
        d1 = [ln(F/K) + 0.5*sigma^2*T] / (sigma*sqrt(T))
        d2 = d1 - sigma*sqrt(T)
"""

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union


class OptionType(Enum):
    """Option type enumeration."""
    CALL = "call"
    PUT = "put"


@dataclass
class EuropeanOption:
    """
    European option specification.

    Attributes:
        strike: Strike price
        expiry: Time to expiry in years
        option_type: Call or Put
        notional: Contract notional (default 1.0)
    """
    strike: float
    expiry: float
    option_type: OptionType = OptionType.CALL
    notional: float = 1.0

    @property
    def is_call(self) -> bool:
        return self.option_type == OptionType.CALL


def black76_call(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    discount_factor: float = 1.0
) -> float:
    """
    Calculate Black-76 call option price.

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility (annualized)
        time: Time to expiry in years
        discount_factor: Discount factor to payment date

    Returns:
        Discounted call option price
    """
    if time <= 0:
        return discount_factor * max(forward - strike, 0.0)

    if strike <= 0:
        return discount_factor * (forward - strike)

    if vol <= 0:
        return discount_factor * max(forward - strike, 0.0)

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    return discount_factor * (forward * norm.cdf(d1) - strike * norm.cdf(d2))


def black76_put(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    discount_factor: float = 1.0
) -> float:
    """
    Calculate Black-76 put option price.

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility (annualized)
        time: Time to expiry in years
        discount_factor: Discount factor to payment date

    Returns:
        Discounted put option price
    """
    if time <= 0:
        return discount_factor * max(strike - forward, 0.0)

    if strike <= 0:
        return 0.0

    if vol <= 0:
        return discount_factor * max(strike - forward, 0.0)

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    return discount_factor * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def black76_price(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    is_call: bool = True,
    discount_factor: float = 1.0
) -> float:
    """
    Calculate Black-76 option price.

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility (annualized)
        time: Time to expiry in years
        is_call: True for call, False for put
        discount_factor: Discount factor to payment date

    Returns:
        Discounted option price
    """
    if is_call:
        return black76_call(forward, strike, vol, time, discount_factor)
    else:
        return black76_put(forward, strike, vol, time, discount_factor)


def black76_delta(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    is_call: bool = True,
    discount_factor: float = 1.0
) -> float:
    """
    Calculate Black-76 delta (dPrice/dForward).

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility
        time: Time to expiry
        is_call: True for call, False for put
        discount_factor: Discount factor

    Returns:
        Delta value
    """
    if time <= 0 or vol <= 0:
        if is_call:
            return discount_factor if forward > strike else 0.0
        else:
            return -discount_factor if forward < strike else 0.0

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)

    if is_call:
        return discount_factor * norm.cdf(d1)
    else:
        return -discount_factor * norm.cdf(-d1)


def black76_gamma(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    discount_factor: float = 1.0
) -> float:
    """
    Calculate Black-76 gamma (d2Price/dForward2).

    Gamma is the same for call and put.

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility
        time: Time to expiry
        discount_factor: Discount factor

    Returns:
        Gamma value (per unit forward move squared)
    """
    if time <= 0 or vol <= 0:
        return 0.0

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)

    return discount_factor * norm.pdf(d1) / (forward * vol * sqrt_t)


def black76_vega(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    discount_factor: float = 1.0
) -> float:
    """
    Calculate Black-76 vega (dPrice/dVol).

    Vega is the same for call and put.

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility
        time: Time to expiry
        discount_factor: Discount factor

    Returns:
        Vega value (per unit vol move)
    """
    if time <= 0 or vol <= 0:
        return 0.0

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)

    return discount_factor * forward * sqrt_t * norm.pdf(d1)


def black76_theta(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    is_call: bool = True,
    discount_factor: float = 1.0,
    rate: float = 0.0
) -> float:
    """
    Calculate Black-76 theta (dPrice/dTime, typically negative).

    Args:
        forward: Forward price
        strike: Strike price
        vol: Black volatility
        time: Time to expiry
        is_call: True for call, False for put
        discount_factor: Discount factor
        rate: Continuously compounded rate (for discounting effect)

    Returns:
        Theta value (price change per year, divide by 365 for daily)
    """
    if time <= 0 or vol <= 0:
        return 0.0

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    # Time decay from option
    theta_vol = -discount_factor * forward * norm.pdf(d1) * vol / (2 * sqrt_t)

    # Time decay from discounting
    if is_call:
        price = black76_call(forward, strike, vol, time, discount_factor)
    else:
        price = black76_put(forward, strike, vol, time, discount_factor)

    theta_discount = rate * price

    return theta_vol + theta_discount


def black76_implied_vol(
    forward: float,
    strike: float,
    price: float,
    time: float,
    is_call: bool = True,
    discount_factor: float = 1.0,
    vol_guess: float = 0.2,
    max_iter: int = 100,
    tol: float = 1e-10
) -> float:
    """
    Calculate Black-76 implied volatility from option price.

    Uses Brent's method for root finding.

    Args:
        forward: Forward price
        strike: Strike price
        price: Market option price
        time: Time to expiry
        is_call: True for call, False for put
        discount_factor: Discount factor
        vol_guess: Initial volatility guess
        max_iter: Maximum iterations
        tol: Convergence tolerance

    Returns:
        Implied volatility

    Raises:
        ValueError: If implied vol cannot be found
    """
    if time <= 0:
        raise ValueError("Cannot compute implied vol for expired option")

    # Calculate intrinsic value
    if is_call:
        intrinsic = discount_factor * max(forward - strike, 0.0)
    else:
        intrinsic = discount_factor * max(strike - forward, 0.0)

    # Check bounds
    if price < intrinsic - 1e-10:
        raise ValueError(f"Price {price} below intrinsic {intrinsic}")

    if abs(price - intrinsic) < 1e-12:
        return 0.0

    # Maximum option value
    if is_call:
        max_price = discount_factor * forward
    else:
        max_price = discount_factor * strike

    if price > max_price + 1e-10:
        raise ValueError(f"Price {price} above maximum {max_price}")

    # Objective function
    def objective(vol):
        model_price = black76_price(forward, strike, vol, time, is_call, discount_factor)
        return model_price - price

    # Find bracketing interval
    vol_low = 1e-6
    vol_high = 5.0

    # Check if solution exists in bracket
    try:
        f_low = objective(vol_low)
        f_high = objective(vol_high)

        if f_low * f_high > 0:
            # Expand bracket
            vol_high = 10.0
            f_high = objective(vol_high)

        if f_low * f_high > 0:
            raise ValueError("Cannot bracket implied vol solution")

        return brentq(objective, vol_low, vol_high, xtol=tol, maxiter=max_iter)
    except Exception as e:
        raise ValueError(f"Implied vol calculation failed: {e}")


class EuropeanPricer:
    """
    European option pricer using Black-76 model.

    Based on Cortex CM/CMVanilla/CMEuroOptionOTC pricing.
    """

    def __init__(
        self,
        forward_curve=None,
        vol_curve=None,
        discount_curve=None
    ):
        """
        Initialize European pricer.

        Args:
            forward_curve: Forward price curve
            vol_curve: Volatility curve
            discount_curve: Discount factor curve
        """
        self.forward_curve = forward_curve
        self.vol_curve = vol_curve
        self.discount_curve = discount_curve

    def price(
        self,
        option: EuropeanOption,
        forward: Optional[float] = None,
        vol: Optional[float] = None,
        discount_factor: Optional[float] = None
    ) -> float:
        """
        Price a European option.

        Args:
            option: European option specification
            forward: Forward price (or use curve)
            vol: Volatility (or use curve)
            discount_factor: Discount factor (or use curve)

        Returns:
            Option price
        """
        # Get market data
        if forward is None:
            if self.forward_curve is None:
                raise ValueError("Forward price required")
            forward = self.forward_curve.get_forward(option.expiry)

        if vol is None:
            if self.vol_curve is None:
                raise ValueError("Volatility required")
            vol = self.vol_curve.get_vol(option.expiry)

        if discount_factor is None:
            if self.discount_curve is None:
                discount_factor = 1.0
            else:
                discount_factor = self.discount_curve.get_discount_factor(option.expiry)

        # Calculate price
        price = black76_price(
            forward=forward,
            strike=option.strike,
            vol=vol,
            time=option.expiry,
            is_call=option.is_call,
            discount_factor=discount_factor
        )

        return price * option.notional

    def delta(
        self,
        option: EuropeanOption,
        forward: Optional[float] = None,
        vol: Optional[float] = None,
        discount_factor: Optional[float] = None
    ) -> float:
        """Calculate option delta."""
        if forward is None:
            forward = self.forward_curve.get_forward(option.expiry)
        if vol is None:
            vol = self.vol_curve.get_vol(option.expiry)
        if discount_factor is None:
            discount_factor = 1.0 if self.discount_curve is None else \
                self.discount_curve.get_discount_factor(option.expiry)

        return black76_delta(
            forward, option.strike, vol, option.expiry,
            option.is_call, discount_factor
        ) * option.notional

    def gamma(
        self,
        option: EuropeanOption,
        forward: Optional[float] = None,
        vol: Optional[float] = None,
        discount_factor: Optional[float] = None
    ) -> float:
        """Calculate option gamma."""
        if forward is None:
            forward = self.forward_curve.get_forward(option.expiry)
        if vol is None:
            vol = self.vol_curve.get_vol(option.expiry)
        if discount_factor is None:
            discount_factor = 1.0 if self.discount_curve is None else \
                self.discount_curve.get_discount_factor(option.expiry)

        return black76_gamma(
            forward, option.strike, vol, option.expiry, discount_factor
        ) * option.notional

    def vega(
        self,
        option: EuropeanOption,
        forward: Optional[float] = None,
        vol: Optional[float] = None,
        discount_factor: Optional[float] = None
    ) -> float:
        """Calculate option vega."""
        if forward is None:
            forward = self.forward_curve.get_forward(option.expiry)
        if vol is None:
            vol = self.vol_curve.get_vol(option.expiry)
        if discount_factor is None:
            discount_factor = 1.0 if self.discount_curve is None else \
                self.discount_curve.get_discount_factor(option.expiry)

        return black76_vega(
            forward, option.strike, vol, option.expiry, discount_factor
        ) * option.notional

    def theta(
        self,
        option: EuropeanOption,
        forward: Optional[float] = None,
        vol: Optional[float] = None,
        discount_factor: Optional[float] = None,
        daily: bool = True
    ) -> float:
        """Calculate option theta."""
        if forward is None:
            forward = self.forward_curve.get_forward(option.expiry)
        if vol is None:
            vol = self.vol_curve.get_vol(option.expiry)
        if discount_factor is None:
            discount_factor = 1.0 if self.discount_curve is None else \
                self.discount_curve.get_discount_factor(option.expiry)

        theta = black76_theta(
            forward, option.strike, vol, option.expiry,
            option.is_call, discount_factor
        ) * option.notional

        if daily:
            theta /= 365

        return theta

    def implied_vol(
        self,
        option: EuropeanOption,
        price: float,
        forward: Optional[float] = None,
        discount_factor: Optional[float] = None
    ) -> float:
        """Calculate implied volatility from price."""
        if forward is None:
            forward = self.forward_curve.get_forward(option.expiry)
        if discount_factor is None:
            discount_factor = 1.0 if self.discount_curve is None else \
                self.discount_curve.get_discount_factor(option.expiry)

        # Adjust for notional
        price_per_unit = price / option.notional

        return black76_implied_vol(
            forward, option.strike, price_per_unit, option.expiry,
            option.is_call, discount_factor
        )
