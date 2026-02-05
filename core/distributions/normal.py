"""
Normal (Bachelier) pricing law.

Based on Cortex Finance/Law/BasicLaws.cpp - NormalLaw class.
"""

import numpy as np
from scipy.stats import norm
from typing import Optional, List

from .base import ILaw, OptionType


class NormalLaw(ILaw):
    """
    Normal (Bachelier) pricing law.

    The underlying follows a normal distribution:
        dS = sigma * dW

    This is the Bachelier model, often used for rates and spreads.
    """

    def callprice(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate Bachelier (normal) call price.

        Formula:
            Call = (F-K)*N(d) + sigma*sqrt(T)*phi(d)
            d = (F-K) / (sigma*sqrt(T))

        where phi is the standard normal PDF.
        """
        if time <= 0.0 or sigma < 0.0:
            raise ValueError(f"Normal domain error: time={time}, sigma={sigma}")

        if sigma == 0.0:
            return max(forward - strike, 0.0)

        sqrt_time = np.sqrt(time)
        d = (forward - strike) / (sigma * sqrt_time)

        return (forward - strike) * norm.cdf(d) + sigma * sqrt_time * norm.pdf(d)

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

        BinaryCall = N(d) where d = (F-K) / (sigma*sqrt(T))
        """
        if time <= 0.0 or sigma < 0.0:
            raise ValueError(f"Normal domain error: time={time}, sigma={sigma}")

        if sigma == 0.0:
            return 1.0 if forward >= strike else 0.0

        sqrt_time = np.sqrt(time)
        d = (forward - strike) / (sigma * sqrt_time)

        return norm.cdf(d)

    def lawtype(self) -> str:
        return "Normal"

    def low(self) -> Optional[float]:
        return None  # No lower bound (can go negative)

    def high(self) -> Optional[float]:
        return None

    def volguess(self, forward: float) -> float:
        if forward <= 0.0:
            return 0.01
        return 0.1 * forward

    def bound(self, nstdev: float, time: float, forward: float, sigma: float) -> float:
        """
        Return value at nstdev standard deviations.

        For normal: bound = F + nstdev * sigma * sqrt(T)
        """
        return forward + nstdev * sigma * np.sqrt(time)

    def parameternames(self) -> List[str]:
        return []


class NormalAbsLaw(ILaw):
    """
    Normal law with absorbing boundary.

    The distribution is truncated at a boundary value.
    Used for modeling assets that cannot go below a certain level.
    """

    def __init__(self, boundary: float = 0.0):
        """
        Initialize NormalAbsLaw with absorbing boundary.

        Args:
            boundary: Lower bound where distribution is absorbed
        """
        self._boundary = boundary

    @property
    def boundary(self) -> float:
        return self._boundary

    @boundary.setter
    def boundary(self, value: float):
        self._boundary = value

    def callprice(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate call price with absorbing boundary.

        Uses reflection principle for absorbed normal process.
        """
        if time <= 0.0 or forward <= self._boundary or sigma < 0.0:
            raise ValueError(
                f"NormalAbs domain error: time={time}, forward={forward}, sigma={sigma}"
            )

        if strike < self._boundary:
            return forward - strike

        if sigma == 0.0:
            return max(forward - strike, 0.0)

        sqrt_time = np.sqrt(time)

        # Standard normal call
        d1 = (forward - strike) / (sigma * sqrt_time)
        call1 = (forward - strike) * norm.cdf(d1) + sigma * sqrt_time * norm.pdf(d1)

        # Reflected term
        d2 = (2 * self._boundary - strike - forward) / (sigma * sqrt_time)
        call2 = (2 * self._boundary - strike - forward) * norm.cdf(d2) + sigma * sqrt_time * norm.pdf(d2)

        return call1 - call2

    def binarycallprice(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """Calculate binary call price with absorbing boundary."""
        if time <= 0.0 or forward <= self._boundary or sigma < 0.0:
            raise ValueError(
                f"NormalAbs domain error: time={time}, forward={forward}, sigma={sigma}"
            )

        if strike < self._boundary:
            return 1.0

        if sigma == 0.0:
            return 1.0 if forward >= strike else 0.0

        sqrt_time = np.sqrt(time)
        d1 = (forward - strike) / (sigma * sqrt_time)
        d2 = (2 * self._boundary - strike - forward) / (sigma * sqrt_time)

        return norm.cdf(d1) - norm.cdf(d2)

    def lawtype(self) -> str:
        return "Normal Absorbing"

    def low(self) -> Optional[float]:
        return self._boundary

    def high(self) -> Optional[float]:
        return None

    def volguess(self, forward: float) -> float:
        if forward <= self._boundary:
            return 0.01
        return 0.1 * (forward - self._boundary)

    def bound(self, nstdev: float, time: float, forward: float, sigma: float) -> float:
        if forward <= self._boundary:
            raise ValueError(f"Forward {forward} must be above boundary {self._boundary}")
        return max(forward + nstdev * sigma * np.sqrt(time), self._boundary)

    def parameternames(self) -> List[str]:
        return ["Boundary"]

    def parametervalue(self, name: str) -> float:
        if name.upper() == "BOUNDARY":
            return self._boundary
        raise ValueError(f"Parameter not recognized: {name}")

    def hasparameter(self, name: str) -> bool:
        return name.upper() == "BOUNDARY"

    def discontinuitypoints(self, time: float, forward: float, sigma: float) -> List[float]:
        return [self._boundary]

    def discontinuityvalues(self, time: float, forward: float, sigma: float) -> List[float]:
        # Mass at boundary
        sqrt_time = np.sqrt(time)
        return [2.0 * norm.cdf((forward - self._boundary) / (sigma * sqrt_time)) - 1.0]


# Singleton instance for convenience
_normal_law = None


def normal() -> NormalLaw:
    """Return a singleton NormalLaw instance."""
    global _normal_law
    if _normal_law is None:
        _normal_law = NormalLaw()
    return _normal_law


def bachelier_call(strike: float, time: float, forward: float, sigma: float) -> float:
    """
    Convenience function for Bachelier call price.

    Args:
        strike: Option strike
        time: Time to expiry in years
        forward: Forward price
        sigma: Normal (basis point) volatility

    Returns:
        Undiscounted call price
    """
    return normal().callprice(strike, time, forward, sigma)


def bachelier_put(strike: float, time: float, forward: float, sigma: float) -> float:
    """
    Convenience function for Bachelier put price.

    Args:
        strike: Option strike
        time: Time to expiry in years
        forward: Forward price
        sigma: Normal volatility

    Returns:
        Undiscounted put price
    """
    return normal().price(OptionType.PUT, strike, time, forward, sigma)
