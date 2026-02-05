"""
ATM Volatility curves for commodities.

Based on Cortex CM/CMMkt/Interface.h:ICMVolCurve
"""

import numpy as np
from typing import Optional, Union
from enum import Enum
from scipy import interpolate


class VolInterpType(Enum):
    """Interpolation type for volatility."""
    EXACT = "exact"               # No interpolation
    LINEAR = "linear"             # Linear interpolation
    VARIANCE_LINEAR = "var_lin"   # Linear in variance
    CUBIC = "cubic"               # Cubic spline


class VolCurve:
    """
    ATM Volatility curve for commodities.

    Based on Cortex CM/CMMkt ICMVolCurve interface.

    Stores ATM implied volatilities at specified forward times.
    """

    def __init__(
        self,
        pricing_date: float,
        forward_times: np.ndarray,
        implied_vols: np.ndarray,
        fixing_times: Optional[np.ndarray] = None,
        interp_type: VolInterpType = VolInterpType.LINEAR,
        is_spread: bool = False,
        asset_id: Optional[str] = None
    ):
        """
        Initialize volatility curve.

        Args:
            pricing_date: Pricing date as year fraction
            forward_times: Forward expiry times (year fractions)
            implied_vols: ATM implied volatilities
            fixing_times: Option fixing times (defaults to forward times)
            interp_type: Interpolation method
            is_spread: Whether this is a spread curve
            asset_id: Asset identifier
        """
        if len(forward_times) != len(implied_vols):
            raise ValueError("Forward times and vols must have same length")

        if len(forward_times) == 0:
            raise ValueError("At least one point required")

        # Sort by forward time
        sort_idx = np.argsort(forward_times)
        self._forward_times = np.array(forward_times)[sort_idx]
        self._implied_vols = np.array(implied_vols)[sort_idx]

        if fixing_times is None:
            self._fixing_times = self._forward_times.copy()
        else:
            self._fixing_times = np.array(fixing_times)[sort_idx]

        self._pricing_date = pricing_date
        self._interp_type = interp_type
        self._is_spread = is_spread
        self._asset_id = asset_id

        # Build interpolator
        self._build_interpolator()

    def _build_interpolator(self) -> None:
        """Build the volatility interpolator."""
        if len(self._forward_times) == 1:
            # Single point - constant extrapolation
            self._interp_func = lambda t: self._implied_vols[0]
            self._var_interp_func = None
            return

        if self._interp_type == VolInterpType.EXACT:
            self._interp_func = None
            self._var_interp_func = None
        elif self._interp_type == VolInterpType.LINEAR:
            self._interp_func = interpolate.interp1d(
                self._forward_times, self._implied_vols,
                kind='linear',
                fill_value='extrapolate'
            )
            self._var_interp_func = None
        elif self._interp_type == VolInterpType.VARIANCE_LINEAR:
            # Linear in total variance
            times_from_today = self._fixing_times - self._pricing_date
            times_from_today = np.maximum(times_from_today, 1e-6)
            total_var = self._implied_vols**2 * times_from_today

            self._var_interp_func = interpolate.interp1d(
                self._forward_times, total_var,
                kind='linear',
                fill_value='extrapolate'
            )
            self._time_interp_func = interpolate.interp1d(
                self._forward_times, times_from_today,
                kind='linear',
                fill_value='extrapolate'
            )
            self._interp_func = None
        elif self._interp_type == VolInterpType.CUBIC:
            self._interp_func = interpolate.interp1d(
                self._forward_times, self._implied_vols,
                kind='cubic',
                fill_value='extrapolate'
            )
            self._var_interp_func = None
        else:
            raise ValueError(f"Unknown interpolation type: {self._interp_type}")

    def vol(self, forward_time: float) -> float:
        """
        Get ATM implied volatility at specified forward time.

        Args:
            forward_time: Forward expiry time

        Returns:
            ATM implied volatility
        """
        if self._interp_type == VolInterpType.EXACT:
            idx = np.searchsorted(self._forward_times, forward_time)
            if idx >= len(self._forward_times):
                return self._implied_vols[-1]
            if idx == 0:
                return self._implied_vols[0]
            if abs(self._forward_times[idx] - forward_time) < abs(self._forward_times[idx-1] - forward_time):
                return self._implied_vols[idx]
            return self._implied_vols[idx-1]

        if self._interp_type == VolInterpType.VARIANCE_LINEAR:
            var = float(self._var_interp_func(forward_time))
            t = float(self._time_interp_func(forward_time))
            return np.sqrt(var / max(t, 1e-6))

        return float(self._interp_func(forward_time))

    def vols_at(self, forward_times: np.ndarray) -> np.ndarray:
        """
        Get ATM vols at multiple times.

        Args:
            forward_times: Array of forward times

        Returns:
            Array of ATM implied volatilities
        """
        return np.array([self.vol(t) for t in forward_times])

    def get_fixing_time(self, forward_time: float) -> float:
        """
        Get fixing time for a given forward time.

        Args:
            forward_time: Forward expiry time

        Returns:
            Corresponding fixing time
        """
        idx = np.searchsorted(self._forward_times, forward_time)
        if idx >= len(self._forward_times):
            return self._fixing_times[-1]
        if idx == 0:
            return self._fixing_times[0]
        # Interpolate fixing time
        t0, t1 = self._forward_times[idx-1], self._forward_times[idx]
        f0, f1 = self._fixing_times[idx-1], self._fixing_times[idx]
        alpha = (forward_time - t0) / (t1 - t0)
        return f0 + alpha * (f1 - f0)

    @property
    def today(self) -> float:
        """Pricing date."""
        return self._pricing_date

    @property
    def forward_times(self) -> np.ndarray:
        """Forward expiry times."""
        return self._forward_times.copy()

    @property
    def fixing_times(self) -> np.ndarray:
        """Option fixing times."""
        return self._fixing_times.copy()

    @property
    def implied_vols(self) -> np.ndarray:
        """ATM implied volatilities at pillars."""
        return self._implied_vols.copy()

    @property
    def is_spread(self) -> bool:
        """Whether this is a spread curve."""
        return self._is_spread

    @property
    def interp_type(self) -> VolInterpType:
        """Interpolation method."""
        return self._interp_type

    @property
    def asset_id(self) -> Optional[str]:
        """Asset identifier."""
        return self._asset_id

    def shift(
        self,
        spread: Union["VolCurve", float],
        additive: bool = True
    ) -> "VolCurve":
        """
        Create a shifted vol curve.

        Args:
            spread: Spread curve or constant shift
            additive: If True, add spread; if False, multiply

        Returns:
            New shifted vol curve
        """
        if isinstance(spread, (int, float)):
            if additive:
                new_vols = self._implied_vols + spread
            else:
                new_vols = self._implied_vols * spread
        else:
            spread_vols = spread.vols_at(self._forward_times)
            if additive:
                new_vols = self._implied_vols + spread_vols
            else:
                new_vols = self._implied_vols * spread_vols

        return VolCurve(
            self._pricing_date,
            self._forward_times,
            new_vols,
            self._fixing_times,
            self._interp_type,
            self._is_spread,
            self._asset_id
        )

    def change_pricing_date(self, new_date: float) -> "VolCurve":
        """
        Create curve with new pricing date.

        Args:
            new_date: New pricing date

        Returns:
            New vol curve with adjusted pricing date
        """
        return VolCurve(
            new_date,
            self._forward_times,
            self._implied_vols,
            self._fixing_times,
            self._interp_type,
            self._is_spread,
            self._asset_id
        )

    def __repr__(self) -> str:
        return (f"VolCurve(today={self._pricing_date}, "
                f"n_pillars={len(self._forward_times)}, "
                f"interp={self._interp_type.value})")
