"""
European options on commodities.

Based on Cortex CM/CMVanilla/CMEuroOptionOTC.hs and EQ/EQVanilla
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass
from enum import Enum

from core.distributions import LognormalLaw, OptionType as DistOptionType


class PayoffType(Enum):
    """Option payoff type."""
    CALL = "call"
    PUT = "put"
    SWAP = "swap"  # Forward-like payoff
    DIGITAL_CALL = "digital_call"
    DIGITAL_PUT = "digital_put"


@dataclass
class EuropeanOption:
    """
    European option on a commodity.

    Based on Cortex CM/CMVanilla/CMEuroOptionOTC.

    Attributes:
        expiry: Option expiry date (year fraction)
        strike: Strike price
        payoff_type: Call, Put, or Digital
        notional: Contract notional (positive for long)
        settlement_date: Settlement date (defaults to expiry)
        fixing_date: Price fixing date (defaults to expiry)
        currency: Payment currency
        asset_id: Underlying asset identifier
    """
    expiry: float
    strike: float
    payoff_type: PayoffType = PayoffType.CALL
    notional: float = 1.0
    settlement_date: Optional[float] = None
    fixing_date: Optional[float] = None
    currency: Optional[str] = None
    asset_id: Optional[str] = None

    def __post_init__(self):
        if self.settlement_date is None:
            self.settlement_date = self.expiry
        if self.fixing_date is None:
            self.fixing_date = self.expiry

    def payoff(self, spot: float) -> float:
        """
        Calculate payoff at expiry.

        Args:
            spot: Spot price at expiry

        Returns:
            Option payoff
        """
        if self.payoff_type == PayoffType.CALL:
            return self.notional * max(spot - self.strike, 0.0)
        elif self.payoff_type == PayoffType.PUT:
            return self.notional * max(self.strike - spot, 0.0)
        elif self.payoff_type == PayoffType.SWAP:
            return self.notional * (spot - self.strike)
        elif self.payoff_type == PayoffType.DIGITAL_CALL:
            return self.notional if spot > self.strike else 0.0
        elif self.payoff_type == PayoffType.DIGITAL_PUT:
            return self.notional if spot < self.strike else 0.0
        else:
            raise ValueError(f"Unknown payoff type: {self.payoff_type}")

    def price_black(
        self,
        forward: float,
        vol: float,
        time_to_expiry: float,
        discount_factor: float = 1.0
    ) -> float:
        """
        Price using Black-76 formula.

        Args:
            forward: Forward price
            vol: Black volatility
            time_to_expiry: Time to fixing date
            discount_factor: Discount factor to settlement

        Returns:
            Option price
        """
        law = LognormalLaw()

        if time_to_expiry <= 0:
            # At or past expiry
            return self.payoff(forward) * discount_factor

        if self.payoff_type == PayoffType.CALL:
            price = law.callprice(self.strike, time_to_expiry, forward, vol)
        elif self.payoff_type == PayoffType.PUT:
            price = law.putprice(self.strike, time_to_expiry, forward, vol)
        elif self.payoff_type == PayoffType.SWAP:
            price = forward - self.strike
        elif self.payoff_type == PayoffType.DIGITAL_CALL:
            price = law.binarycallprice(self.strike, time_to_expiry, forward, vol)
        elif self.payoff_type == PayoffType.DIGITAL_PUT:
            price = law.binaryputprice(self.strike, time_to_expiry, forward, vol)
        else:
            raise ValueError(f"Unknown payoff type: {self.payoff_type}")

        return self.notional * price * discount_factor

    def delta(
        self,
        forward: float,
        vol: float,
        time_to_expiry: float,
        discount_factor: float = 1.0
    ) -> float:
        """
        Calculate delta (sensitivity to forward).

        Args:
            forward: Forward price
            vol: Black volatility
            time_to_expiry: Time to fixing
            discount_factor: Discount factor

        Returns:
            Delta
        """
        law = LognormalLaw()

        if time_to_expiry <= 0:
            if self.payoff_type == PayoffType.CALL:
                return self.notional * discount_factor if forward > self.strike else 0.0
            elif self.payoff_type == PayoffType.PUT:
                return -self.notional * discount_factor if forward < self.strike else 0.0
            elif self.payoff_type == PayoffType.SWAP:
                return self.notional * discount_factor
            else:
                return 0.0

        if self.payoff_type in [PayoffType.CALL, PayoffType.PUT]:
            opt_type = DistOptionType.CALL if self.payoff_type == PayoffType.CALL else DistOptionType.PUT
            delta = law.delta(opt_type, self.strike, time_to_expiry, forward, vol)
        elif self.payoff_type == PayoffType.SWAP:
            delta = 1.0
        else:
            # Digital delta via bump
            bump = forward * 0.0001
            price_up = self.price_black(forward + bump, vol, time_to_expiry, 1.0)
            price_down = self.price_black(forward - bump, vol, time_to_expiry, 1.0)
            delta = (price_up - price_down) / (2 * bump)
            return delta * discount_factor

        return self.notional * delta * discount_factor

    def gamma(
        self,
        forward: float,
        vol: float,
        time_to_expiry: float,
        discount_factor: float = 1.0
    ) -> float:
        """
        Calculate gamma (second derivative to forward).

        Args:
            forward: Forward price
            vol: Black volatility
            time_to_expiry: Time to fixing
            discount_factor: Discount factor

        Returns:
            Gamma
        """
        if time_to_expiry <= 0:
            return 0.0

        law = LognormalLaw()

        if self.payoff_type in [PayoffType.CALL, PayoffType.PUT]:
            opt_type = DistOptionType.CALL  # Gamma same for call/put
            gamma = law.gamma(opt_type, self.strike, time_to_expiry, forward, vol)
        else:
            # Numerical gamma
            bump = forward * 0.001
            delta_up = self.delta(forward + bump, vol, time_to_expiry, 1.0)
            delta_down = self.delta(forward - bump, vol, time_to_expiry, 1.0)
            gamma = (delta_up - delta_down) / (2 * bump)
            return gamma * discount_factor

        return self.notional * gamma * discount_factor

    def vega(
        self,
        forward: float,
        vol: float,
        time_to_expiry: float,
        discount_factor: float = 1.0
    ) -> float:
        """
        Calculate vega (sensitivity to volatility).

        Args:
            forward: Forward price
            vol: Black volatility
            time_to_expiry: Time to fixing
            discount_factor: Discount factor

        Returns:
            Vega (per 1% vol move)
        """
        if time_to_expiry <= 0:
            return 0.0

        law = LognormalLaw()

        if self.payoff_type in [PayoffType.CALL, PayoffType.PUT]:
            opt_type = DistOptionType.CALL  # Vega same for call/put
            vega = law.vega(opt_type, self.strike, time_to_expiry, forward, vol)
        else:
            # Numerical vega
            bump = 0.01
            price_up = self.price_black(forward, vol + bump, time_to_expiry, 1.0)
            price_down = self.price_black(forward, vol - bump, time_to_expiry, 1.0)
            vega = (price_up - price_down) / 2
            return self.notional * vega * discount_factor

        return self.notional * vega * discount_factor

    def theta(
        self,
        forward: float,
        vol: float,
        time_to_expiry: float,
        discount_factor: float = 1.0,
        rate: float = 0.0
    ) -> float:
        """
        Calculate theta (time decay per day).

        Args:
            forward: Forward price
            vol: Black volatility
            time_to_expiry: Time to fixing
            discount_factor: Discount factor
            rate: Risk-free rate

        Returns:
            Theta (per day, negative for long options)
        """
        if time_to_expiry <= 0:
            return 0.0

        # Numerical theta via 1-day bump
        day_frac = 1.0 / 365.0
        new_time = time_to_expiry - day_frac
        new_df = discount_factor * np.exp(rate * day_frac)

        price_now = self.price_black(forward, vol, time_to_expiry, discount_factor)
        price_later = self.price_black(forward, vol, max(new_time, 0), new_df)

        return price_later - price_now

    def implied_vol(
        self,
        market_price: float,
        forward: float,
        time_to_expiry: float,
        discount_factor: float = 1.0
    ) -> float:
        """
        Calculate implied volatility from market price.

        Args:
            market_price: Market option price
            forward: Forward price
            time_to_expiry: Time to fixing
            discount_factor: Discount factor

        Returns:
            Implied Black volatility
        """
        from scipy.optimize import brentq

        # Adjust price for notional and discounting
        undiscounted_price = market_price / (self.notional * discount_factor)

        if self.payoff_type not in [PayoffType.CALL, PayoffType.PUT]:
            raise ValueError("Can only compute implied vol for calls and puts")

        law = LognormalLaw()
        opt_type = DistOptionType.CALL if self.payoff_type == PayoffType.CALL else DistOptionType.PUT

        return law.impliedvol(
            opt_type,
            self.strike,
            time_to_expiry,
            forward,
            undiscounted_price
        )


def black_call(
    strike: float,
    forward: float,
    vol: float,
    time: float,
    discount_factor: float = 1.0
) -> float:
    """
    Black-76 call price.

    Args:
        strike: Strike price
        forward: Forward price
        vol: Black volatility
        time: Time to expiry
        discount_factor: Discount factor

    Returns:
        Call price
    """
    law = LognormalLaw()
    return discount_factor * law.callprice(strike, time, forward, vol)


def black_put(
    strike: float,
    forward: float,
    vol: float,
    time: float,
    discount_factor: float = 1.0
) -> float:
    """
    Black-76 put price.

    Args:
        strike: Strike price
        forward: Forward price
        vol: Black volatility
        time: Time to expiry
        discount_factor: Discount factor

    Returns:
        Put price
    """
    law = LognormalLaw()
    return discount_factor * law.putprice(strike, time, forward, vol)
