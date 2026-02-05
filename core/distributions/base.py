"""
Base interface for pricing laws (ILaw).

Based on Cortex Finance/Law/Interface.h
"""

from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional, List, Tuple
import numpy as np


class OptionType(Enum):
    """Option types supported by pricing laws."""
    FORWARD = "forward"
    CALL = "call"
    PUT = "put"
    STRADDLE = "straddle"
    BINARY_CALL = "binary_call"
    BINARY_PUT = "binary_put"


class ILaw(ABC):
    """
    Abstract base class for pricing laws (distributions).

    Based on Cortex Finance::Law::ILaw interface.
    All pricing laws must implement the core methods for option pricing,
    implied volatility calculation, and distribution properties.
    """

    @abstractmethod
    def callprice(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate undiscounted call option price.

        Args:
            strike: Option strike price
            time: Time to expiry in years
            forward: Forward price of the underlying
            sigma: Volatility parameter (interpretation depends on law type)

        Returns:
            Undiscounted call option price
        """
        pass

    def price(
        self,
        option_type: OptionType,
        strike: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate option price for any option type.

        Args:
            option_type: Type of option (call, put, etc.)
            strike: Option strike price
            time: Time to expiry in years
            forward: Forward price of the underlying
            sigma: Volatility parameter
            bump: Bump size for numerical derivatives (default 0)

        Returns:
            Undiscounted option price
        """
        if option_type == OptionType.FORWARD:
            return forward - strike
        elif option_type == OptionType.CALL:
            return self.callprice(strike, time, forward, sigma)
        elif option_type == OptionType.PUT:
            call = self.callprice(strike, time, forward, sigma)
            put = call - (forward - strike)
            return max(put, max(strike - forward, 0.0))
        elif option_type == OptionType.STRADDLE:
            call = self.callprice(strike, time, forward, sigma)
            return 2 * call - (forward - strike)
        elif option_type == OptionType.BINARY_CALL:
            return self.binarycallprice(strike, time, forward, sigma, bump)
        elif option_type == OptionType.BINARY_PUT:
            return 1.0 - self.binarycallprice(strike, time, forward, sigma, bump)
        else:
            raise ValueError(f"Option type not recognized: {option_type}")

    def delta(
        self,
        option_type: OptionType,
        strike: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate option delta (dPrice/dForward).

        Uses finite difference if bump > 0, otherwise uses default bump of 0.0001.
        """
        bump_used = bump if bump > 0 else 0.0001
        price_up = self.price(option_type, strike, time, forward + bump_used / 2, sigma, bump)
        price_down = self.price(option_type, strike, time, forward - bump_used / 2, sigma, bump)
        return (price_up - price_down) / bump_used

    def binarycallprice(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate binary call price (digital that pays 1 if S > K).

        Default implementation uses finite difference on call prices.
        """
        bump_used = bump if bump > 0 else 0.0001
        call_down = self.callprice(strike - bump_used / 2.0, time, forward, sigma)
        call_up = self.callprice(strike + bump_used / 2.0, time, forward, sigma)
        return (call_down - call_up) / bump_used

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
        Calculate implied volatility from option price.

        Uses Brent's method for root finding.

        Args:
            option_type: Type of option
            strike: Option strike price
            time: Time to expiry
            forward: Forward price
            price: Market price of the option
            bump: Bump size for numerical derivatives

        Returns:
            Implied volatility
        """
        from scipy.optimize import brentq

        # Calculate intrinsic value
        if option_type == OptionType.CALL:
            intrinsic = max(forward - strike, 0.0)
        elif option_type == OptionType.PUT:
            intrinsic = max(strike - forward, 0.0)
        elif option_type == OptionType.STRADDLE:
            intrinsic = max(forward - strike, 0.0) + max(strike - forward, 0.0)
        else:
            raise ValueError(f"Implied vol not supported for option type: {option_type}")

        # Check if price equals intrinsic
        if abs(intrinsic - price) < 1e-15:
            return 0.0

        if price < intrinsic:
            raise ValueError(
                f"Price {price} is less than intrinsic value {intrinsic} "
                f"for {option_type.value} with strike {strike}, forward {forward}"
            )

        # Objective function: model price - market price
        def objective(vol):
            return self.price(option_type, strike, time, forward, vol, bump) - price

        # Find bracketing interval
        vol_guess = self.volguess(forward)
        vol_low = vol_guess * 0.01
        vol_high = vol_guess * 5.0

        # Expand bracket if needed
        max_iter = 50
        for _ in range(max_iter):
            if objective(vol_low) * objective(vol_high) < 0:
                break
            vol_low *= 0.5
            vol_high *= 2.0

        return brentq(objective, vol_low, vol_high, xtol=1e-10)

    def cdf(
        self,
        x: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate cumulative distribution function at x.

        P(S <= x) = 1 - BinaryCall(x)
        """
        result = 1.0 - self.binarycallprice(x, time, forward, sigma, bump)
        # Clamp to [epsilon, 1-epsilon] for numerical stability
        return min(max(result, 1e-7), 1.0 - 1e-7)

    def inversecdf(
        self,
        p: float,
        time: float,
        forward: float,
        sigma: float,
        bump: float = 0.0
    ) -> float:
        """
        Calculate inverse CDF (quantile function).

        Args:
            p: Probability (0 < p < 1)
            time: Time to expiry
            forward: Forward price
            sigma: Volatility
            bump: Bump size

        Returns:
            Value x such that CDF(x) = p
        """
        from scipy.optimize import brentq

        def objective(x):
            return self.cdf(x, time, forward, sigma, bump) - p

        # Initial bounds
        x_low = self.bound(-4.0, time, forward, sigma)
        x_high = self.bound(4.0, time, forward, sigma)

        # Respect law bounds
        low_bound = self.low()
        high_bound = self.high()
        if low_bound is not None:
            x_low = max(x_low, low_bound + 1e-10)
        if high_bound is not None:
            x_high = min(x_high, high_bound - 1e-10)

        return brentq(objective, x_low, x_high, xtol=1e-10)

    @abstractmethod
    def lawtype(self) -> str:
        """Return the name of this law type."""
        pass

    def low(self) -> Optional[float]:
        """Return lower bound of distribution support, or None if unbounded."""
        return None

    def high(self) -> Optional[float]:
        """Return upper bound of distribution support, or None if unbounded."""
        return None

    def volguess(self, forward: float) -> float:
        """Return a reasonable initial guess for volatility."""
        return 0.1

    def bound(self, nstdev: float, time: float, forward: float, sigma: float) -> float:
        """
        Return a value at nstdev standard deviations from the mean.

        Used for setting integration bounds and finding bracket intervals.
        """
        return forward + nstdev * sigma * np.sqrt(time)

    def hasparameter(self, name: str) -> bool:
        """Check if this law has a parameter with the given name."""
        return name.upper() in [p.upper() for p in self.parameternames()]

    def parameternames(self) -> List[str]:
        """Return list of parameter names for this law."""
        return []

    def parametervalue(self, name: str) -> float:
        """Return value of named parameter."""
        raise ValueError(f"Parameter not recognized: {name}")

    def discontinuitypoints(
        self,
        time: float,
        forward: float,
        sigma: float
    ) -> List[float]:
        """Return list of discontinuity points in the distribution."""
        return []

    def discontinuityvalues(
        self,
        time: float,
        forward: float,
        sigma: float
    ) -> List[float]:
        """Return CDF jumps at discontinuity points."""
        return []
