"""
Lognormal (Black-Scholes) pricing law.

Based on Cortex Finance/Law/BasicLaws.cpp - LognormalLaw class.
"""

import numpy as np
from scipy.stats import norm
from typing import Optional, List

from .base import ILaw, OptionType


class LognormalLaw(ILaw):
    """
    Lognormal (Black-Scholes) pricing law.

    The underlying follows a lognormal distribution:
        dS/S = sigma * dW

    This is the standard Black-Scholes model.
    """

    def callprice(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate Black-Scholes call price.

        Formula:
            Call = F*N(d1) - K*N(d0)
            d0 = [ln(F/K) - 0.5*sigma^2*T] / (sigma*sqrt(T))
            d1 = d0 + sigma*sqrt(T)
        """
        if time <= 0.0 or forward <= 0.0 or sigma < 0.0:
            raise ValueError(
                f"Lognormal domain error: time={time}, forward={forward}, sigma={sigma}"
            )

        if strike <= 0.0:
            return forward - strike

        if sigma == 0.0:
            return max(forward - strike, 0.0)

        sqrt_time = np.sqrt(time)
        d0 = (np.log(forward / strike) - 0.5 * sigma * sigma * time) / (sigma * sqrt_time)
        d1 = d0 + sigma * sqrt_time

        return forward * norm.cdf(d1) - strike * norm.cdf(d0)

    def binarycallprice(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate binary call price analytically.

        BinaryCall = N(d0) where d0 = [ln(F/K) - 0.5*sigma^2*T] / (sigma*sqrt(T))
        """
        if time <= 0.0 or forward <= 0.0 or sigma < 0.0:
            raise ValueError(
                f"Lognormal domain error: time={time}, forward={forward}, sigma={sigma}"
            )

        if strike <= 0.0:
            return 1.0

        if sigma == 0.0:
            return 1.0 if forward >= strike else 0.0

        sqrt_time = np.sqrt(time)
        d0 = (np.log(forward / strike) - 0.5 * sigma * sigma * time) / (sigma * sqrt_time)

        return norm.cdf(d0)

    def lawtype(self) -> str:
        return "Lognormal"

    def low(self) -> Optional[float]:
        return 0.0

    def high(self) -> Optional[float]:
        return None

    def volguess(self, forward: float) -> float:
        return 0.1

    def bound(self, nstdev: float, time: float, forward: float, sigma: float) -> float:
        """
        Return value at nstdev standard deviations.

        For lognormal: bound = F * exp(nstdev * sigma * sqrt(T))
        """
        if forward <= 0:
            raise ValueError(f"Forward must be positive, got {forward}")
        return forward * np.exp(nstdev * sigma * np.sqrt(time))

    def parameternames(self) -> List[str]:
        return []


# Singleton instance for convenience
_lognormal_law = None


def lognormal() -> LognormalLaw:
    """Return a singleton LognormalLaw instance."""
    global _lognormal_law
    if _lognormal_law is None:
        _lognormal_law = LognormalLaw()
    return _lognormal_law


def black_call(strike: float, time: float, forward: float, sigma: float) -> float:
    """
    Convenience function for Black-Scholes call price.

    Args:
        strike: Option strike
        time: Time to expiry in years
        forward: Forward price
        sigma: Black volatility

    Returns:
        Undiscounted call price
    """
    return lognormal().callprice(strike, time, forward, sigma)


def black_put(strike: float, time: float, forward: float, sigma: float) -> float:
    """
    Convenience function for Black-Scholes put price.

    Args:
        strike: Option strike
        time: Time to expiry in years
        forward: Forward price
        sigma: Black volatility

    Returns:
        Undiscounted put price
    """
    return lognormal().price(OptionType.PUT, strike, time, forward, sigma)


def black_impliedvol(
    option_type: OptionType,
    strike: float,
    time: float,
    forward: float,
    price: float
) -> float:
    """
    Calculate Black-Scholes implied volatility.

    Args:
        option_type: Call or Put
        strike: Option strike
        time: Time to expiry
        forward: Forward price
        price: Market option price

    Returns:
        Implied Black volatility
    """
    return lognormal().impliedvol(option_type, strike, time, forward, price)
