"""
Volatility smile surface for commodities.

Based on Cortex CM/CMMkt/Interface.h:ICMSmiles
"""

import numpy as np
from typing import Optional, List, Dict, Any, Union
from enum import Enum
from scipy import interpolate


class SmileAxisType(Enum):
    """Strike axis type for smile parameterization."""
    QUICK_DELTA = "quick_delta"      # Delta-based (0-1)
    STRIKE_ABS = "strike_abs"         # Absolute strike
    STRIKE_DIFF = "strike_diff"       # Difference from ATM
    STRIKE_RATIO = "strike_ratio"     # Ratio to forward
    LOG_MONEYNESS = "log_moneyness"   # ln(K/F)


class SmileInterpType(Enum):
    """Interpolation type for smile."""
    LINEAR = "linear"
    CUBIC = "cubic_spline"
    SABR = "sabr"
    SVI = "svi"


class SmileSurface:
    """
    Volatility smile surface for commodities.

    Based on Cortex CM/CMMkt ICMSmiles interface.

    Stores vol spreads (relative to ATM) parameterized by strike axis.
    """

    def __init__(
        self,
        pricing_date: float,
        forward_times: np.ndarray,
        axis: Union[np.ndarray, List[np.ndarray]],
        vol_spreads: Union[np.ndarray, List[np.ndarray]],
        axis_type: SmileAxisType = SmileAxisType.QUICK_DELTA,
        interp_type: Union[SmileInterpType, List[SmileInterpType]] = SmileInterpType.CUBIC,
        asset_id: Optional[str] = None
    ):
        """
        Initialize smile surface.

        Args:
            pricing_date: Pricing date as year fraction
            forward_times: Forward expiry times (year fractions)
            axis: Strike axis values (common or per-pillar)
            vol_spreads: Vol spreads at each (time, axis) point
            axis_type: Type of strike axis
            interp_type: Interpolation method (common or per-pillar)
            asset_id: Asset identifier
        """
        self._pricing_date = pricing_date
        self._forward_times = np.array(forward_times)
        self._axis_type = axis_type
        self._asset_id = asset_id

        n_pillars = len(forward_times)

        # Handle common vs per-pillar axis
        if isinstance(axis, np.ndarray) and axis.ndim == 1:
            # Common axis
            self._common_axis = True
            self._axis = [axis.copy() for _ in range(n_pillars)]
        else:
            # Per-pillar axis
            self._common_axis = False
            self._axis = [np.array(a) for a in axis]

        # Handle vol spreads
        if isinstance(vol_spreads, np.ndarray) and vol_spreads.ndim == 2:
            # 2D array: rows=axis, cols=time
            self._vol_spreads = [vol_spreads[:, i].copy() for i in range(n_pillars)]
        else:
            self._vol_spreads = [np.array(vs) for vs in vol_spreads]

        # Handle interp type
        if isinstance(interp_type, SmileInterpType):
            self._interp_types = [interp_type] * n_pillars
        else:
            self._interp_types = list(interp_type)

        # Build interpolators
        self._build_interpolators()

    def _build_interpolators(self) -> None:
        """Build smile interpolators for each pillar."""
        self._interpolators = []

        for i in range(len(self._forward_times)):
            axis = self._axis[i]
            spreads = self._vol_spreads[i]
            interp_type = self._interp_types[i]

            if len(axis) < 2:
                # Single point - constant
                interp = lambda x, v=spreads[0]: v
            elif interp_type == SmileInterpType.LINEAR:
                interp = interpolate.interp1d(
                    axis, spreads,
                    kind='linear',
                    fill_value='extrapolate'
                )
            elif interp_type == SmileInterpType.CUBIC:
                if len(axis) >= 4:
                    interp = interpolate.interp1d(
                        axis, spreads,
                        kind='cubic',
                        fill_value='extrapolate'
                    )
                else:
                    interp = interpolate.interp1d(
                        axis, spreads,
                        kind='linear',
                        fill_value='extrapolate'
                    )
            else:
                # Default to linear for SABR/SVI (would need full calibration)
                interp = interpolate.interp1d(
                    axis, spreads,
                    kind='linear',
                    fill_value='extrapolate'
                )

            self._interpolators.append(interp)

    def get_spread(
        self,
        forward_time: float,
        x: float,
        axis_type: Optional[SmileAxisType] = None
    ) -> float:
        """
        Get vol spread at given forward time and strike axis value.

        Args:
            forward_time: Forward expiry time
            x: Strike axis value
            axis_type: Override axis type (conversion not implemented)

        Returns:
            Vol spread from ATM
        """
        # Find surrounding pillars
        idx = np.searchsorted(self._forward_times, forward_time)

        if idx == 0:
            return float(self._interpolators[0](x))
        if idx >= len(self._forward_times):
            return float(self._interpolators[-1](x))

        # Linear interpolation in time
        t0 = self._forward_times[idx - 1]
        t1 = self._forward_times[idx]
        alpha = (forward_time - t0) / (t1 - t0)

        spread0 = float(self._interpolators[idx - 1](x))
        spread1 = float(self._interpolators[idx](x))

        return (1 - alpha) * spread0 + alpha * spread1

    def get_pillar_spread(
        self,
        pillar_idx: int,
        x: float
    ) -> float:
        """
        Get vol spread at a specific pillar.

        Args:
            pillar_idx: Pillar index
            x: Strike axis value

        Returns:
            Vol spread from ATM
        """
        return float(self._interpolators[pillar_idx](x))

    def get_pillar_axis(self, pillar_idx: int) -> np.ndarray:
        """Get axis for a specific pillar."""
        return self._axis[pillar_idx].copy()

    def get_pillar_spreads(self, pillar_idx: int) -> np.ndarray:
        """Get vol spreads for a specific pillar."""
        return self._vol_spreads[pillar_idx].copy()

    def get_pillar_interp_type(self, pillar_idx: int) -> SmileInterpType:
        """Get interpolation type for a specific pillar."""
        return self._interp_types[pillar_idx]

    @property
    def today(self) -> float:
        """Pricing date."""
        return self._pricing_date

    @property
    def forward_times(self) -> np.ndarray:
        """Forward expiry times."""
        return self._forward_times.copy()

    @property
    def axis_type(self) -> SmileAxisType:
        """Strike axis type."""
        return self._axis_type

    @property
    def asset_id(self) -> Optional[str]:
        """Asset identifier."""
        return self._asset_id

    @property
    def n_pillars(self) -> int:
        """Number of time pillars."""
        return len(self._forward_times)

    def change_pricing_date(self, new_date: float) -> "SmileSurface":
        """
        Create surface with new pricing date.

        Args:
            new_date: New pricing date

        Returns:
            New smile surface
        """
        return SmileSurface(
            new_date,
            self._forward_times,
            self._axis,
            self._vol_spreads,
            self._axis_type,
            self._interp_types,
            self._asset_id
        )

    def parallel_shift(self, shift: float) -> "SmileSurface":
        """
        Create parallel-shifted smile surface.

        Args:
            shift: Constant shift to add to all spreads

        Returns:
            New shifted smile surface
        """
        new_spreads = [vs + shift for vs in self._vol_spreads]
        return SmileSurface(
            self._pricing_date,
            self._forward_times,
            self._axis,
            new_spreads,
            self._axis_type,
            self._interp_types,
            self._asset_id
        )

    def __repr__(self) -> str:
        return (f"SmileSurface(today={self._pricing_date}, "
                f"n_pillars={len(self._forward_times)}, "
                f"axis_type={self._axis_type.value})")


def quick_delta_to_strike(
    delta: float,
    forward: float,
    vol: float,
    time: float,
    is_call: bool = True
) -> float:
    """
    Convert quick delta to strike.

    Args:
        delta: Quick delta (0-1)
        forward: Forward price
        vol: ATM volatility
        time: Time to expiry
        is_call: Whether delta is for call (True) or put (False)

    Returns:
        Strike price
    """
    from scipy.stats import norm

    if time <= 0 or vol <= 0:
        return forward

    sqrt_t = np.sqrt(time)
    inv_delta = norm.ppf(delta) if is_call else norm.ppf(1 - delta)

    # K = F * exp(-inv_cdf(delta) * vol * sqrt(T) + 0.5 * vol^2 * T)
    return forward * np.exp(-inv_delta * vol * sqrt_t + 0.5 * vol**2 * time)


def strike_to_quick_delta(
    strike: float,
    forward: float,
    vol: float,
    time: float,
    is_call: bool = True
) -> float:
    """
    Convert strike to quick delta.

    Args:
        strike: Strike price
        forward: Forward price
        vol: ATM volatility
        time: Time to expiry
        is_call: Whether to return call delta (True) or put delta (False)

    Returns:
        Quick delta (0-1)
    """
    from scipy.stats import norm

    if time <= 0 or vol <= 0:
        return 0.5 if strike == forward else (1.0 if strike < forward else 0.0)

    sqrt_t = np.sqrt(time)
    d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * sqrt_t)

    if is_call:
        return norm.cdf(d1)
    else:
        return norm.cdf(-d1)
