"""
Forward and Future contracts.

Based on Cortex EQ/EQFlow/Forward.hs and CM/CMFlow concepts.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass


@dataclass
class Forward:
    """
    Forward contract on a commodity.

    A forward contract is an agreement to buy or sell the underlying
    at a specified future date (delivery/expiry) for a specified price.

    Attributes:
        delivery_date: Delivery/expiry date (year fraction)
        strike: Contracted forward price
        notional: Contract size (positive for long, negative for short)
        settlement_date: Settlement date (defaults to delivery_date)
        currency: Payment currency
        asset_id: Underlying asset identifier
    """
    delivery_date: float
    strike: float
    notional: float = 1.0
    settlement_date: Optional[float] = None
    currency: Optional[str] = None
    asset_id: Optional[str] = None

    def __post_init__(self):
        if self.settlement_date is None:
            self.settlement_date = self.delivery_date

    def payoff(self, spot: float) -> float:
        """
        Calculate payoff at expiry.

        Args:
            spot: Spot price at delivery

        Returns:
            Payoff = notional * (spot - strike)
        """
        return self.notional * (spot - self.strike)

    def price(
        self,
        forward: float,
        discount_factor: float = 1.0
    ) -> float:
        """
        Price the forward contract.

        Args:
            forward: Forward price for delivery date
            discount_factor: Discount factor to settlement date

        Returns:
            Present value of the forward
        """
        return self.notional * (forward - self.strike) * discount_factor

    def delta(self) -> float:
        """
        Calculate delta (sensitivity to forward price).

        Returns:
            Delta = notional
        """
        return self.notional


@dataclass
class Future:
    """
    Exchange-traded futures contract.

    Similar to forward but with daily margining and standardized terms.

    Attributes:
        delivery_date: Delivery/expiry date (year fraction)
        contract_size: Size per contract
        n_contracts: Number of contracts (positive for long)
        tick_size: Minimum price movement
        tick_value: Value per tick
        last_trade_date: Last trading date
        currency: Contract currency
        asset_id: Underlying asset identifier
    """
    delivery_date: float
    contract_size: float = 1.0
    n_contracts: int = 1
    tick_size: float = 0.01
    tick_value: Optional[float] = None
    last_trade_date: Optional[float] = None
    currency: Optional[str] = None
    asset_id: Optional[str] = None

    def __post_init__(self):
        if self.tick_value is None:
            self.tick_value = self.tick_size * self.contract_size
        if self.last_trade_date is None:
            self.last_trade_date = self.delivery_date

    @property
    def notional(self) -> float:
        """Total notional = n_contracts * contract_size."""
        return self.n_contracts * self.contract_size

    def mark_to_market(
        self,
        current_price: float,
        entry_price: float
    ) -> float:
        """
        Calculate mark-to-market P&L.

        Args:
            current_price: Current futures price
            entry_price: Entry/previous settlement price

        Returns:
            Daily P&L from price movement
        """
        price_change = current_price - entry_price
        n_ticks = price_change / self.tick_size
        return self.n_contracts * n_ticks * self.tick_value

    def price(
        self,
        futures_price: float,
        entry_price: float = 0.0
    ) -> float:
        """
        Price the futures position.

        Note: With daily margining, futures price = forward price
        (assuming no convexity adjustment needed).

        Args:
            futures_price: Current futures price
            entry_price: Entry price (for P&L calculation)

        Returns:
            Mark-to-market value
        """
        return self.mark_to_market(futures_price, entry_price)

    def delta(self) -> float:
        """
        Calculate delta.

        Returns:
            Delta = n_contracts * contract_size
        """
        return self.notional
