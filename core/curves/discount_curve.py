"""
Discount factor curves.

Based on Cortex Finance/IR concepts.
"""

import numpy as np
from typing import Optional
from enum import Enum
from scipy import interpolate


class DiscountInterpType(Enum):
    """Interpolation type for discount factors."""
    LOG_LINEAR = "log_linear"   # Linear in log(DF) - constant forward rate
    LINEAR = "linear"           # Linear in DF
    CUBIC = "cubic"             # Cubic spline


class DiscountCurve:
    """
    Discount factor curve for present value calculations.

    Stores discount factors and provides interpolation.
    """

    def __init__(
        self,
        pricing_date: float,
        times: np.ndarray,
        discount_factors: np.ndarray,
        interp_type: DiscountInterpType = DiscountInterpType.LOG_LINEAR,
        currency: Optional[str] = None
    ):
        """
        Initialize discount curve.

        Args:
            pricing_date: Pricing date as year fraction
            times: Times from pricing date (year fractions)
            discount_factors: Discount factors at times
            interp_type: Interpolation method
            currency: Currency code
        """
        if len(times) != len(discount_factors):
            raise ValueError("Times and DFs must have same length")

        # Sort by time
        sort_idx = np.argsort(times)
        self._times = np.array(times)[sort_idx]
        self._dfs = np.array(discount_factors)[sort_idx]

        # Ensure DF(0) = 1 if not specified
        if len(self._times) == 0 or self._times[0] > 0:
            self._times = np.concatenate([[0.0], self._times])
            self._dfs = np.concatenate([[1.0], self._dfs])

        self._pricing_date = pricing_date
        self._interp_type = interp_type
        self._currency = currency

        self._build_interpolator()

    def _build_interpolator(self) -> None:
        """Build the discount factor interpolator."""
        if len(self._times) == 1:
            self._interp_func = lambda t: self._dfs[0]
            return

        if self._interp_type == DiscountInterpType.LOG_LINEAR:
            log_dfs = np.log(self._dfs)
            log_interp = interpolate.interp1d(
                self._times, log_dfs,
                kind='linear',
                fill_value='extrapolate'
            )
            self._interp_func = lambda t: np.exp(log_interp(t))
        elif self._interp_type == DiscountInterpType.LINEAR:
            self._interp_func = interpolate.interp1d(
                self._times, self._dfs,
                kind='linear',
                fill_value='extrapolate'
            )
        elif self._interp_type == DiscountInterpType.CUBIC:
            self._interp_func = interpolate.interp1d(
                self._times, self._dfs,
                kind='cubic',
                fill_value='extrapolate'
            )
        else:
            raise ValueError(f"Unknown interpolation type: {self._interp_type}")

    def df(self, time: float) -> float:
        """
        Get discount factor at specified time.

        Args:
            time: Time from pricing date (year fraction)

        Returns:
            Discount factor
        """
        return float(self._interp_func(time))

    def dfs_at(self, times: np.ndarray) -> np.ndarray:
        """
        Get discount factors at multiple times.

        Args:
            times: Array of times

        Returns:
            Array of discount factors
        """
        return np.array([self.df(t) for t in times])

    def forward_rate(self, t1: float, t2: float) -> float:
        """
        Get forward rate between two times.

        Args:
            t1: Start time
            t2: End time

        Returns:
            Simply compounded forward rate
        """
        if t2 <= t1:
            raise ValueError("End time must be after start time")

        df1 = self.df(t1)
        df2 = self.df(t2)

        return (df1 / df2 - 1) / (t2 - t1)

    def zero_rate(self, time: float) -> float:
        """
        Get continuously compounded zero rate.

        Args:
            time: Time from pricing date

        Returns:
            Zero rate
        """
        if time <= 0:
            return 0.0

        return -np.log(self.df(time)) / time

    @property
    def today(self) -> float:
        """Pricing date."""
        return self._pricing_date

    @property
    def times(self) -> np.ndarray:
        """Pillar times."""
        return self._times.copy()

    @property
    def discount_factors(self) -> np.ndarray:
        """Discount factors at pillars."""
        return self._dfs.copy()

    @property
    def currency(self) -> Optional[str]:
        """Currency code."""
        return self._currency

    @property
    def interp_type(self) -> DiscountInterpType:
        """Interpolation method."""
        return self._interp_type

    def shift(self, parallel_shift: float) -> "DiscountCurve":
        """
        Create parallel-shifted curve.

        Args:
            parallel_shift: Shift in zero rates (additive)

        Returns:
            New shifted discount curve
        """
        new_dfs = self._dfs * np.exp(-parallel_shift * self._times)
        return DiscountCurve(
            self._pricing_date,
            self._times,
            new_dfs,
            self._interp_type,
            self._currency
        )

    @classmethod
    def from_zero_rates(
        cls,
        pricing_date: float,
        times: np.ndarray,
        zero_rates: np.ndarray,
        interp_type: DiscountInterpType = DiscountInterpType.LOG_LINEAR,
        currency: Optional[str] = None
    ) -> "DiscountCurve":
        """
        Create discount curve from zero rates.

        Args:
            pricing_date: Pricing date
            times: Pillar times
            zero_rates: Continuously compounded zero rates
            interp_type: Interpolation method
            currency: Currency code

        Returns:
            New discount curve
        """
        dfs = np.exp(-zero_rates * times)
        return cls(pricing_date, times, dfs, interp_type, currency)

    @classmethod
    def flat(
        cls,
        pricing_date: float,
        rate: float,
        max_time: float = 30.0,
        currency: Optional[str] = None
    ) -> "DiscountCurve":
        """
        Create flat discount curve.

        Args:
            pricing_date: Pricing date
            rate: Constant zero rate
            max_time: Maximum time horizon
            currency: Currency code

        Returns:
            Flat discount curve
        """
        times = np.array([0.0, max_time])
        dfs = np.exp(-rate * times)
        return cls(pricing_date, times, dfs, DiscountInterpType.LOG_LINEAR, currency)

    def __repr__(self) -> str:
        return (f"DiscountCurve(today={self._pricing_date}, "
                f"n_pillars={len(self._times)}, "
                f"interp={self._interp_type.value})")
