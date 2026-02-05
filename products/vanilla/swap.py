"""
Commodity swaps.

Based on Cortex CM/CMFlow/CMRawSwap.hs and CMBasketSwap.hs
"""

import numpy as np
from typing import List, Optional
from dataclasses import dataclass, field
from enum import Enum


class LegType(Enum):
    """Type of swap leg."""
    FIXED = "fixed"
    FLOAT = "float"


@dataclass
class SwapLeg:
    """
    A single leg of a commodity swap.

    Attributes:
        leg_type: Fixed or floating leg
        periods: List of (start, end, payment_date) tuples
        notionals: Notional per period (can be single value or array)
        fixed_prices: Fixed prices per period (for fixed leg)
        weights: Weights per fixing within period (for float leg)
        currency: Payment currency
        asset_id: Underlying asset (for float leg)
    """
    leg_type: LegType
    periods: List[tuple]  # (start, end, payment_date)
    notionals: np.ndarray
    fixed_prices: Optional[np.ndarray] = None
    weights: Optional[List[np.ndarray]] = None
    currency: Optional[str] = None
    asset_id: Optional[str] = None

    def __post_init__(self):
        n = len(self.periods)

        # Expand single notional to array
        if isinstance(self.notionals, (int, float)):
            self.notionals = np.full(n, self.notionals)
        elif len(self.notionals) == 1:
            self.notionals = np.full(n, self.notionals[0])

        # Validate fixed leg has prices
        if self.leg_type == LegType.FIXED:
            if self.fixed_prices is None:
                raise ValueError("Fixed leg must have fixed_prices")
            if isinstance(self.fixed_prices, (int, float)):
                self.fixed_prices = np.full(n, self.fixed_prices)
            elif len(self.fixed_prices) == 1:
                self.fixed_prices = np.full(n, self.fixed_prices[0])

    @property
    def n_periods(self) -> int:
        """Number of periods."""
        return len(self.periods)

    def cashflows_fixed(self) -> List[tuple]:
        """
        Get fixed leg cashflows.

        Returns:
            List of (payment_date, cashflow) tuples
        """
        if self.leg_type != LegType.FIXED:
            raise ValueError("Not a fixed leg")

        cfs = []
        for i, (_, _, pay_date) in enumerate(self.periods):
            cf = self.notionals[i] * self.fixed_prices[i]
            cfs.append((pay_date, cf))
        return cfs

    def expected_cashflow_float(
        self,
        forward_curve,
        period_idx: int
    ) -> float:
        """
        Calculate expected cashflow for a floating period.

        Args:
            forward_curve: Forward price curve
            period_idx: Period index

        Returns:
            Expected cashflow (notional * avg_forward)
        """
        if self.leg_type != LegType.FLOAT:
            raise ValueError("Not a float leg")

        start, end, _ = self.periods[period_idx]
        notional = self.notionals[period_idx]

        # Simple average forward for the period
        # In practice, would use actual fixing dates and weights
        avg_forward = forward_curve.price(end)

        return notional * avg_forward


@dataclass
class CommoditySwap:
    """
    Commodity swap contract.

    A swap exchanges a fixed price for a floating average price
    over multiple periods.

    Based on Cortex CM/CMFlow structures.

    Attributes:
        pay_leg: Leg that is paid (typically fixed)
        receive_leg: Leg that is received (typically float)
        settlement_type: Cash or physical
    """
    pay_leg: SwapLeg
    receive_leg: SwapLeg
    settlement_type: str = "cash"

    def price(
        self,
        forward_curve,
        discount_curve,
        pricing_date: float = 0.0
    ) -> float:
        """
        Price the commodity swap.

        Args:
            forward_curve: Forward price curve
            discount_curve: Discount factor curve
            pricing_date: Valuation date

        Returns:
            Net present value of the swap
        """
        pv = 0.0

        # Receive leg value
        for i in range(self.receive_leg.n_periods):
            _, _, pay_date = self.receive_leg.periods[i]

            if pay_date <= pricing_date:
                continue  # Past cashflow

            df = discount_curve.df(pay_date - pricing_date)

            if self.receive_leg.leg_type == LegType.FIXED:
                cf = self.receive_leg.notionals[i] * self.receive_leg.fixed_prices[i]
            else:
                cf = self.receive_leg.expected_cashflow_float(forward_curve, i)

            pv += cf * df

        # Pay leg value (negative)
        for i in range(self.pay_leg.n_periods):
            _, _, pay_date = self.pay_leg.periods[i]

            if pay_date <= pricing_date:
                continue

            df = discount_curve.df(pay_date - pricing_date)

            if self.pay_leg.leg_type == LegType.FIXED:
                cf = self.pay_leg.notionals[i] * self.pay_leg.fixed_prices[i]
            else:
                cf = self.pay_leg.expected_cashflow_float(forward_curve, i)

            pv -= cf * df

        return pv

    def fair_fixed_price(
        self,
        forward_curve,
        discount_curve,
        pricing_date: float = 0.0
    ) -> float:
        """
        Calculate fair fixed price that makes swap NPV = 0.

        Args:
            forward_curve: Forward price curve
            discount_curve: Discount factor curve
            pricing_date: Valuation date

        Returns:
            Fair fixed price
        """
        # Sum of discounted float leg expected values
        float_pv = 0.0
        df_sum = 0.0
        notional_sum = 0.0

        float_leg = self.receive_leg if self.receive_leg.leg_type == LegType.FLOAT else self.pay_leg
        fixed_leg = self.pay_leg if self.pay_leg.leg_type == LegType.FIXED else self.receive_leg

        for i in range(float_leg.n_periods):
            _, _, pay_date = float_leg.periods[i]
            if pay_date <= pricing_date:
                continue

            df = discount_curve.df(pay_date - pricing_date)
            cf = float_leg.expected_cashflow_float(forward_curve, i)
            float_pv += cf * df

        # Sum of discounted fixed leg notionals
        for i in range(fixed_leg.n_periods):
            _, _, pay_date = fixed_leg.periods[i]
            if pay_date <= pricing_date:
                continue

            df = discount_curve.df(pay_date - pricing_date)
            notional = fixed_leg.notionals[i]
            df_sum += df * notional
            notional_sum += notional

        if df_sum == 0:
            return 0.0

        return float_pv / df_sum

    @classmethod
    def create_fixed_float_swap(
        cls,
        periods: List[tuple],
        fixed_price: float,
        notional: float,
        pay_fixed: bool = True,
        currency: Optional[str] = None,
        asset_id: Optional[str] = None
    ) -> "CommoditySwap":
        """
        Create a standard fixed-for-floating swap.

        Args:
            periods: List of (start, end, payment_date) tuples
            fixed_price: Fixed swap price
            notional: Notional amount
            pay_fixed: If True, pay fixed and receive float
            currency: Payment currency
            asset_id: Underlying asset

        Returns:
            CommoditySwap instance
        """
        fixed_leg = SwapLeg(
            leg_type=LegType.FIXED,
            periods=periods,
            notionals=np.full(len(periods), notional),
            fixed_prices=np.full(len(periods), fixed_price),
            currency=currency
        )

        float_leg = SwapLeg(
            leg_type=LegType.FLOAT,
            periods=periods,
            notionals=np.full(len(periods), notional),
            currency=currency,
            asset_id=asset_id
        )

        if pay_fixed:
            return cls(pay_leg=fixed_leg, receive_leg=float_leg)
        else:
            return cls(pay_leg=float_leg, receive_leg=fixed_leg)
