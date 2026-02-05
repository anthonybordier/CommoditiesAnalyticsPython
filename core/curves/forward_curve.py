"""
Forward price curves for commodities.

Based on Cortex CM/CMMkt/Interface.h:ICMPriceCurve
"""

import numpy as np
from typing import Optional, List, Union
from enum import Enum
from scipy import interpolate


class PriceInterpType(Enum):
    """Interpolation type for forward prices."""
    EXACT = "exact"           # No interpolation, exact pillar match
    LINEAR = "linear"         # Linear interpolation
    LOG_LINEAR = "log_linear" # Linear in log-price
    CUBIC = "cubic"           # Cubic spline


class ForwardCurve:
    """
    Forward price curve for commodities.

    Based on Cortex CM/CMMkt ICMPriceCurve interface.

    Stores forward prices at specified pillars and provides interpolation.
    """

    def __init__(
        self,
        pricing_date: float,
        pillars: np.ndarray,
        prices: np.ndarray,
        interp_type: PriceInterpType = PriceInterpType.LINEAR,
        is_spread: bool = False,
        asset_id: Optional[str] = None,
        currency: Optional[str] = None
    ):
        """
        Initialize forward curve.

        Args:
            pricing_date: Pricing date as year fraction
            pillars: Forward delivery times (year fractions)
            prices: Forward prices at pillars
            interp_type: Interpolation method
            is_spread: Whether this is a spread curve
            asset_id: Asset identifier
            currency: Currency code
        """
        if len(pillars) != len(prices):
            raise ValueError("Pillars and prices must have same length")

        if len(pillars) == 0:
            raise ValueError("At least one pillar required")

        # Sort by pillar time
        sort_idx = np.argsort(pillars)
        self._pillars = np.array(pillars)[sort_idx]
        self._prices = np.array(prices)[sort_idx]

        self._pricing_date = pricing_date
        self._interp_type = interp_type
        self._is_spread = is_spread
        self._asset_id = asset_id
        self._currency = currency

        # Build interpolator
        self._build_interpolator()

    def _build_interpolator(self) -> None:
        """Build the price interpolator."""
        if len(self._pillars) == 1:
            # Single point - constant extrapolation
            self._interp_func = lambda t: self._prices[0]
            return

        if self._interp_type == PriceInterpType.EXACT:
            # No interpolation
            self._interp_func = None
        elif self._interp_type == PriceInterpType.LINEAR:
            self._interp_func = interpolate.interp1d(
                self._pillars, self._prices,
                kind='linear',
                fill_value='extrapolate'
            )
        elif self._interp_type == PriceInterpType.LOG_LINEAR:
            log_prices = np.log(self._prices)
            log_interp = interpolate.interp1d(
                self._pillars, log_prices,
                kind='linear',
                fill_value='extrapolate'
            )
            self._interp_func = lambda t: np.exp(log_interp(t))
        elif self._interp_type == PriceInterpType.CUBIC:
            self._interp_func = interpolate.interp1d(
                self._pillars, self._prices,
                kind='cubic',
                fill_value='extrapolate'
            )
        else:
            raise ValueError(f"Unknown interpolation type: {self._interp_type}")

    def price(self, time: float) -> float:
        """
        Get forward price at specified time.

        Args:
            time: Delivery time (year fraction)

        Returns:
            Forward price
        """
        if self._interp_type == PriceInterpType.EXACT:
            # Find exact match or closest pillar
            idx = np.searchsorted(self._pillars, time)
            if idx >= len(self._pillars):
                return self._prices[-1]
            if idx == 0:
                return self._prices[0]
            # Return nearest
            if abs(self._pillars[idx] - time) < abs(self._pillars[idx-1] - time):
                return self._prices[idx]
            return self._prices[idx-1]

        return float(self._interp_func(time))

    def prices_at(self, times: np.ndarray) -> np.ndarray:
        """
        Get forward prices at multiple times.

        Args:
            times: Array of delivery times

        Returns:
            Array of forward prices
        """
        if self._interp_type == PriceInterpType.EXACT:
            return np.array([self.price(t) for t in times])
        return self._interp_func(times)

    @property
    def today(self) -> float:
        """Pricing date."""
        return self._pricing_date

    @property
    def forward_times(self) -> np.ndarray:
        """Pillar times."""
        return self._pillars.copy()

    @property
    def forward_prices(self) -> np.ndarray:
        """Prices at pillars."""
        return self._prices.copy()

    @property
    def is_spread(self) -> bool:
        """Whether this is a spread curve."""
        return self._is_spread

    @property
    def interp_type(self) -> PriceInterpType:
        """Interpolation method."""
        return self._interp_type

    @property
    def asset_id(self) -> Optional[str]:
        """Asset identifier."""
        return self._asset_id

    @property
    def currency(self) -> Optional[str]:
        """Currency code."""
        return self._currency

    def shift(
        self,
        spread: Union["ForwardCurve", float],
        additive: bool = True
    ) -> "ForwardCurve":
        """
        Create a shifted curve.

        Args:
            spread: Spread curve or constant shift
            additive: If True, add spread; if False, multiply

        Returns:
            New shifted forward curve
        """
        if isinstance(spread, (int, float)):
            if additive:
                new_prices = self._prices + spread
            else:
                new_prices = self._prices * spread
        else:
            spread_prices = spread.prices_at(self._pillars)
            if additive:
                new_prices = self._prices + spread_prices
            else:
                new_prices = self._prices * spread_prices

        return ForwardCurve(
            self._pricing_date,
            self._pillars,
            new_prices,
            self._interp_type,
            self._is_spread,
            self._asset_id,
            self._currency
        )

    def change_pricing_date(self, new_date: float) -> "ForwardCurve":
        """
        Create curve with new pricing date.

        Args:
            new_date: New pricing date

        Returns:
            New forward curve with adjusted pricing date
        """
        return ForwardCurve(
            new_date,
            self._pillars,
            self._prices,
            self._interp_type,
            self._is_spread,
            self._asset_id,
            self._currency
        )

    def __repr__(self) -> str:
        return (f"ForwardCurve(today={self._pricing_date}, "
                f"n_pillars={len(self._pillars)}, "
                f"interp={self._interp_type.value})")
