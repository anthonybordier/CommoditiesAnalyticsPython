"""
Commodity Market Data container.

Based on Cortex CM/CMMkt/Interface.h:ICMMarket
"""

import numpy as np
from typing import Optional, Dict, Any, Union
from .forward_curve import ForwardCurve
from .vol_curve import VolCurve
from .smile_surface import SmileSurface, SmileAxisType


class CMMarket:
    """
    Commodity market data container.

    Based on Cortex CM/CMMkt ICMMarket interface.

    Combines forward curve, vol curve, and smile surface.
    """

    def __init__(
        self,
        price_curve: ForwardCurve,
        vol_curve: Optional[VolCurve] = None,
        smile: Optional[SmileSurface] = None,
        model_params: Optional[Dict[str, Dict[str, Any]]] = None,
        check_smile: bool = True
    ):
        """
        Initialize commodity market.

        Args:
            price_curve: Forward price curve
            vol_curve: ATM volatility curve (optional)
            smile: Volatility smile surface (optional)
            model_params: Model parameters by model code
            check_smile: Whether to validate smile consistency
        """
        self._price_curve = price_curve
        self._vol_curve = vol_curve
        self._smile = smile
        self._model_params = model_params or {}

        if check_smile and smile is not None and vol_curve is not None:
            self._validate_smile()

    def _validate_smile(self) -> None:
        """Validate smile is consistent with vol curve."""
        # Check that smile pillars match vol curve
        smile_times = set(self._smile.forward_times)
        vol_times = set(self._vol_curve.forward_times)

        if not smile_times.issubset(vol_times):
            extra = smile_times - vol_times
            raise ValueError(
                f"Smile has times not in vol curve: {extra}"
            )

    @property
    def today(self) -> float:
        """Pricing date."""
        return self._price_curve.today

    @property
    def price_curve(self) -> ForwardCurve:
        """Forward price curve."""
        return self._price_curve

    @property
    def vol_curve(self) -> Optional[VolCurve]:
        """ATM volatility curve."""
        return self._vol_curve

    @property
    def smile(self) -> Optional[SmileSurface]:
        """Volatility smile surface."""
        return self._smile

    def has_vol(self) -> bool:
        """Whether market has volatility data."""
        return self._vol_curve is not None

    def has_smile(self) -> bool:
        """Whether market has smile data."""
        return self._smile is not None

    def get_vol(
        self,
        curve_pt: float,
        x: float,
        axis_type: SmileAxisType
    ) -> float:
        """
        Get total implied volatility at given strike.

        Args:
            curve_pt: Forward time
            x: Strike axis value
            axis_type: Type of strike axis

        Returns:
            Total implied volatility (ATM + smile spread)
        """
        if not self.has_vol():
            raise ValueError("Market has no volatility data")

        atm_vol = self._vol_curve.vol(curve_pt)

        if self.has_smile():
            smile_spread = self._smile.get_spread(curve_pt, x, axis_type)
            return atm_vol + smile_spread

        return atm_vol

    def get_forward(self, time: float) -> float:
        """
        Get forward price at given time.

        Args:
            time: Forward delivery time

        Returns:
            Forward price
        """
        return self._price_curve.price(time)

    def get_model_params(
        self,
        model_code: str,
        override_params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Get model parameters for a given model code.

        Args:
            model_code: Model code (e.g., "Gab2_C", "BS_C")
            override_params: Optional parameter overrides

        Returns:
            Model parameters
        """
        params = self._model_params.get(model_code, {}).copy()
        if override_params:
            params.update(override_params)
        return params

    def has_model_params(self, model_code: str) -> bool:
        """Check if model parameters exist for given code."""
        return model_code in self._model_params

    def parallel_shift_smile(self, shift: float) -> "CMMarket":
        """
        Create market with parallel-shifted smile.

        Args:
            shift: Shift to add to all smile spreads

        Returns:
            New market with shifted smile
        """
        new_smile = None
        if self._smile is not None:
            new_smile = self._smile.parallel_shift(shift)

        return CMMarket(
            self._price_curve,
            self._vol_curve,
            new_smile,
            self._model_params,
            check_smile=False
        )

    def shift_forward(self, shift: float, additive: bool = True) -> "CMMarket":
        """
        Create market with shifted forward curve.

        Args:
            shift: Forward shift amount
            additive: If True add, if False multiply

        Returns:
            New market with shifted forwards
        """
        new_price_curve = self._price_curve.shift(shift, additive)

        return CMMarket(
            new_price_curve,
            self._vol_curve,
            self._smile,
            self._model_params,
            check_smile=False
        )

    def shift_vol(self, shift: float, additive: bool = True) -> "CMMarket":
        """
        Create market with shifted vol curve.

        Args:
            shift: Vol shift amount
            additive: If True add, if False multiply

        Returns:
            New market with shifted vols
        """
        new_vol_curve = None
        if self._vol_curve is not None:
            new_vol_curve = self._vol_curve.shift(shift, additive)

        return CMMarket(
            self._price_curve,
            new_vol_curve,
            self._smile,
            self._model_params,
            check_smile=False
        )

    def change_pricing_date(self, new_date: float) -> "CMMarket":
        """
        Create market with new pricing date.

        Args:
            new_date: New pricing date

        Returns:
            New market with adjusted pricing date
        """
        new_price_curve = self._price_curve.change_pricing_date(new_date)
        new_vol_curve = None
        new_smile = None

        if self._vol_curve is not None:
            new_vol_curve = self._vol_curve.change_pricing_date(new_date)
        if self._smile is not None:
            new_smile = self._smile.change_pricing_date(new_date)

        return CMMarket(
            new_price_curve,
            new_vol_curve,
            new_smile,
            self._model_params,
            check_smile=False
        )

    def __repr__(self) -> str:
        return (f"CMMarket(today={self.today}, "
                f"has_vol={self.has_vol()}, "
                f"has_smile={self.has_smile()})")


def create_cm_markets(
    base_market: CMMarket,
    fwd_shift: float = 0.01,
    vol_shift: float = 0.01,
    sticky_rule: str = "StickyByQuickDelta"
) -> Dict[str, CMMarket]:
    """
    Create market scenarios for Greek calculations.

    Based on Cortex createCMMarkets function.

    Args:
        base_market: Base market data
        fwd_shift: Forward shift for delta (default 1%)
        vol_shift: Vol shift for vega (default 1%)
        sticky_rule: Sticky rule for smile (StickyByQuickDelta or StickyByStrike)

    Returns:
        Dictionary of markets: {original, fwdup, fwddown, volup, voldown, TPlus1}
    """
    markets = {}

    # Original market
    markets["original"] = base_market

    # Forward bumped markets
    spot = base_market.get_forward(base_market.today)
    bump = spot * fwd_shift

    markets["fwdup"] = base_market.shift_forward(bump, additive=True)
    markets["fwddown"] = base_market.shift_forward(-bump, additive=True)

    # Vol bumped markets
    markets["volup"] = base_market.shift_vol(vol_shift, additive=True)
    markets["voldown"] = base_market.shift_vol(-vol_shift, additive=True)

    # T+1 market (1 day forward)
    day_fraction = 1.0 / 365.0
    new_date = base_market.today + day_fraction
    markets["TPlus1"] = base_market.change_pricing_date(new_date)

    return markets
