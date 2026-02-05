"""
SVI (Stochastic Volatility Inspired) volatility parameterization.

Based on Cortex Finance/Law/SVILaw.cpp

SVI Formula (raw parameterization):
    w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))

where:
    w = total implied variance = sigma^2 * T
    k = log-moneyness = ln(K/F)

Parameters:
    a: Level parameter
    b: Slope parameter (b >= 0)
    rho: Rotation parameter (-1 < rho < 1)
    m: Translation parameter
    sigma: Curvature parameter (sigma > 0)
"""

import numpy as np
from typing import Optional, List

from .base import ILaw, OptionType
from .lognormal import lognormal, LognormalLaw


class SVILaw(ILaw):
    """
    SVI volatility parameterization.

    Provides a flexible parameterization for implied volatility smiles
    that is arbitrage-free under certain parameter constraints.
    """

    MIN_VARIANCE = 1e-10
    EPSILON = 1e-8

    def __init__(
        self,
        b: float = 0.1,
        m: float = 0.0,
        rho: float = 0.0,
        sigmasvi: float = 0.1,
        a_guess: Optional[float] = None,
        strike_interp_space: str = "log_forward",
        time: Optional[float] = None,
        atm_vol: Optional[float] = None
    ):
        """
        Initialize SVI law.

        Args:
            b: Slope parameter (b >= 0)
            m: Translation parameter
            rho: Rotation parameter (-1 < rho < 1)
            sigmasvi: Curvature parameter (sigma > 0)
            a_guess: Initial guess for 'a' parameter
            strike_interp_space: "log_forward" or "normalised"
            time: Time to expiry (required for normalised strikes)
            atm_vol: ATM vol (required for normalised strikes)
        """
        if rho < -1.0 or rho > 1.0:
            raise ValueError(f"SVI rho must be in (-1, 1), got {rho}")

        self._b = b
        self._m = m
        self._rho = rho
        self._sigmasvi = sigmasvi
        self._a_guess = a_guess if a_guess is not None else 0.2
        self._strike_interp_space = strike_interp_space.lower()

        self._time = time
        self._atm_vol = atm_vol
        self._total_vol = None

        if self._strike_interp_space == "normalised":
            if time is None or atm_vol is None:
                raise ValueError(
                    "time and atm_vol are required for normalised strike interpolation"
                )
            self._total_vol = atm_vol * np.sqrt(time)

        self._lognormal_law = LognormalLaw()

    def vol(self, strike: float, time: float, forward: float, a: float) -> float:
        """
        Calculate SVI implied volatility.

        Args:
            strike: Option strike
            time: Time to expiry
            forward: Forward price
            a: Level parameter

        Returns:
            Implied lognormal volatility
        """
        # Calculate log-moneyness
        if self._strike_interp_space == "log_forward":
            k = np.log(strike / forward)
        elif self._strike_interp_space == "normalised":
            k = np.log(strike / forward) / self._total_vol
        else:
            raise ValueError(f"Unknown strike interpolation space: {self._strike_interp_space}")

        # SVI variance formula
        km = k - self._m
        variance = a + self._b * (self._rho * km + np.sqrt(km * km + self._sigmasvi * self._sigmasvi))

        # Floor at minimum variance
        if variance < self.MIN_VARIANCE:
            variance = self.MIN_VARIANCE

        return np.sqrt(variance)

    def callprice(self, strike: float, time: float, forward: float, a: float) -> float:
        """
        Calculate SVI call price.

        Uses the implied vol from SVI and prices with lognormal law.
        """
        if time <= 0.0 or forward <= 0.0:
            raise ValueError(f"SVI domain error: time={time}, forward={forward}")

        vol = self.vol(strike, time, forward, a)
        return self._lognormal_law.callprice(strike, time, forward, vol)

    def binarycallprice(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """Calculate binary call using finite difference."""
        call_up = self.callprice(strike * (1 + self.EPSILON), time, forward, sigma)
        call_down = self.callprice(strike * (1 - self.EPSILON), time, forward, sigma)
        return (call_down - call_up) / (2 * self.EPSILON * strike)

    def impliedvol(
        self,
        option_type: OptionType,
        strike: float,
        time: float,
        forward: float,
        price: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate implied 'a' parameter from option price.

        Returns the 'a' parameter that reproduces the given price.
        """
        from scipy.optimize import brentq

        cp = 1.0 if option_type == OptionType.CALL else -1.0 if option_type == OptionType.PUT else 0.0

        if cp == 0.0:
            raise ValueError("impliedvol requires a call or put")

        intrinsic = max(cp * (forward - strike), 0.0)

        if abs(intrinsic - price) < 1e-15:
            return 0.0

        if price < intrinsic:
            raise ValueError(
                f"Price {price} is less than intrinsic {intrinsic}"
            )

        def objective(a):
            return self.price(option_type, strike, time, forward, a, bump) - price

        # Find bracket
        a_low = -self._b * self._sigmasvi * np.sqrt(1 - self._rho * self._rho)
        a_high = a_low + 0.01

        # Expand bracket
        fa = objective(a_low)
        while fa > 0:
            a_low -= 0.01
            fa = objective(a_low)
            if a_low < -10:
                raise ValueError("Could not find lower bracket")

        fb = objective(a_high)
        while fa * fb > 0:
            a_high += 0.01 * 1.1
            fb = objective(a_high)
            if a_high > 10:
                raise ValueError("Could not find upper bracket")

        return brentq(objective, a_low, a_high, xtol=1e-10)

    def correlatedsigma(
        self,
        time: float,
        oldforward: float,
        newforward: float,
        a: float
    ) -> float:
        """For SVI, vol doesn't change with forward (sticky strike)."""
        return a

    def lawtype(self) -> str:
        return "SVI"

    def low(self) -> Optional[float]:
        return 0.0

    def high(self) -> Optional[float]:
        return None

    def volguess(self, forward: float) -> float:
        return self._a_guess

    def bound(self, nstdev: float, time: float, forward: float, a: float) -> float:
        if forward <= 0:
            raise ValueError(f"Forward must be positive, got {forward}")
        return forward * np.exp(nstdev * a * np.sqrt(time))

    def parameternames(self) -> List[str]:
        return ["B", "M", "Rho", "SigmaSVI"]

    def parametervalue(self, name: str) -> float:
        name_upper = name.upper()
        if name_upper == "B":
            return self._b
        elif name_upper == "M":
            return self._m
        elif name_upper == "RHO":
            return self._rho
        elif name_upper == "SIGMASVI":
            return self._sigmasvi
        raise ValueError(f"Parameter not recognized: {name}")

    def hasparameter(self, name: str) -> bool:
        return name.upper() in ["B", "M", "RHO", "SIGMASVI"]

    # Properties
    @property
    def b(self) -> float:
        return self._b

    @property
    def m(self) -> float:
        return self._m

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def sigmasvi(self) -> float:
        return self._sigmasvi


def svi(
    b: float = 0.1,
    m: float = 0.0,
    rho: float = 0.0,
    sigmasvi: float = 0.1,
    a_guess: Optional[float] = None
) -> SVILaw:
    """
    Create an SVI law with given parameters.

    Args:
        b: Slope parameter
        m: Translation parameter
        rho: Rotation parameter
        sigmasvi: Curvature parameter
        a_guess: Initial guess for 'a'

    Returns:
        SVILaw instance
    """
    return SVILaw(b, m, rho, sigmasvi, a_guess)
