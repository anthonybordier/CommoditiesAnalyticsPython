"""
SABR stochastic volatility model.

Based on Cortex Finance/Law/SABRLaw.cpp

SABR Model:
    dF = sigma * F^beta * dW_F
    d(sigma) = alpha * sigma * dW_sigma
    dW_F * dW_sigma = rho * dt

Parameters:
    alpha: Vol of vol
    beta: CEV exponent (0=normal, 1=lognormal)
    rho: Correlation between forward and vol
    shift: Forward shift for negative rates
"""

import numpy as np
from scipy.stats import norm
from typing import Optional, List

from .base import ILaw, OptionType
from .lognormal import lognormal
from .normal import normal


class SABRLaw(ILaw):
    """
    SABR stochastic volatility pricing law.

    Implements the Hagan et al. (2002) SABR implied volatility formula.
    Can produce either lognormal or normal implied volatilities.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 1.0,
        rho: float = 0.0,
        shift: float = 0.0,
        lognormal_output: bool = True
    ):
        """
        Initialize SABR law.

        Args:
            alpha: Vol of vol parameter
            beta: CEV exponent (0 to 1)
            rho: Forward-vol correlation (-1 to 1)
            shift: Forward shift for negative rates
            lognormal_output: If True, output lognormal vol; if False, normal vol
        """
        if alpha < 0.0 or beta < 0.0 or rho < -1.0 or rho >= 1.0:
            raise ValueError(
                f"SABR domain error: alpha={alpha}, beta={beta}, rho={rho}"
            )
        self._alpha = alpha
        self._beta = beta
        self._rho = rho
        self._shift = shift
        self._lognormal = lognormal_output

    def lognormalvol(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float
    ) -> float:
        """
        Calculate SABR lognormal implied volatility (Hagan formula).

        Args:
            strike: Strike price (should be shifted)
            time: Time to expiry
            forward: Forward price (should be shifted)
            sigma: ATM volatility parameter

        Returns:
            Implied lognormal (Black) volatility
        """
        F = forward
        K = strike
        alpha = self._alpha
        beta = self._beta
        rho = self._rho

        # Handle ATM case
        if abs(F - K) < 1e-12:
            # ATM formula: σ_B(F,F) = σ / F^(1-β) * [1 + T * corrections]
            fk = F
            fk_one_minus_beta = fk ** (1.0 - beta)
            u = alpha / sigma * fk ** ((1.0 - beta) / 2.0)

            c = 1.0 + sigma * sigma * time / fk_one_minus_beta * (
                (1.0 - beta) ** 2 / 24.0
                + rho * beta * u / 4.0
                + (2.0 - 3.0 * rho * rho) / 24.0 * u * u
            )

            return sigma * c / fk_one_minus_beta

        # General case
        FK = F * K
        FK_beta = FK ** ((1.0 - beta) / 2.0)
        log_FK = np.log(F / K)

        u = alpha / sigma * FK_beta
        z = u * log_FK

        # Calculate x(z)
        if abs(z) < 1e-8:
            ratio = 1.0
        else:
            sqrt_term = np.sqrt(1.0 - 2.0 * rho * z + z * z)
            x = np.log((sqrt_term + z - rho) / (1.0 - rho))
            ratio = z / x

        # Higher order corrections
        c = 1.0 + sigma * sigma * time / FK ** (1.0 - beta) * (
            (1.0 - beta) ** 2 / 24.0
            + rho * beta * u / 4.0
            + (2.0 - 3.0 * rho * rho) / 24.0 * u * u
        )

        vol = sigma * ratio * c / (
            FK_beta * (1.0 + ((1.0 - beta) * log_FK) ** 2 / 24.0)
        )

        return vol

    def normalvol(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float
    ) -> float:
        """
        Calculate SABR normal implied volatility.

        Args:
            strike: Strike price (should be shifted)
            time: Time to expiry
            forward: Forward price (should be shifted)
            sigma: ATM volatility parameter

        Returns:
            Implied normal (Bachelier) volatility
        """
        F = forward
        K = strike
        alpha = self._alpha
        beta = self._beta
        rho = self._rho

        FK = F * K

        # Calculate z
        z = alpha / sigma * (F - K) / (FK ** (beta / 2.0))

        # Calculate ratio z/x(z)
        if abs(z) < 1e-8:
            ratio = 1.0
        else:
            sqrt_term = np.sqrt(1.0 - 2.0 * rho * z + z * z)
            x = np.log((sqrt_term + z - rho) / (1.0 - rho))
            ratio = z / x

        # Calculate volatility
        if beta == 0.0:
            vol = sigma * ratio * (1.0 + time * (2.0 - 3.0 * rho * rho) * alpha * alpha / 24.0)
        elif K <= 0.0:
            vol = 0.0
        elif abs(F - K) < 1e-15:
            # ATM case
            FK_beta = FK ** ((1.0 - beta) / 2.0)
            vol = sigma * (F ** beta) * ratio * (
                1.0 + time * (
                    -beta * (2.0 - beta) * sigma * sigma / (24.0 * FK ** (1.0 - beta))
                    + rho * sigma * alpha * beta / (4.0 * FK_beta)
                    + (2.0 - 3.0 * rho * rho) * alpha * alpha / 24.0
                )
            )
        elif beta == 1.0:
            vol = sigma * (F - K) / (np.log(F) - np.log(K)) * ratio * (
                1.0 + time * (
                    -sigma * sigma / 24.0
                    + rho * sigma * alpha / 4.0
                    + (2.0 - 3.0 * rho * rho) * alpha * alpha / 24.0
                )
            )
        else:
            FK_term = FK ** (1.0 - beta)
            FK_beta = FK ** ((1.0 - beta) / 2.0)
            vol = sigma * (1.0 - beta) * (F - K) / (F ** (1.0 - beta) - K ** (1.0 - beta)) * ratio * (
                1.0 + time * (
                    -beta * (2.0 - beta) * sigma * sigma / (24.0 * FK_term)
                    + rho * sigma * alpha * beta / (4.0 * FK_beta)
                    + (2.0 - 3.0 * rho * rho) * alpha * alpha / 24.0
                )
            )

        return vol

    def callprice(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate SABR call price.

        Uses implied vol formula and then prices with lognormal or normal law.
        """
        # Handle beta=0 case
        if self._beta == 0.0:
            if time <= 0.0 or sigma < 0.0:
                raise ValueError(f"SABR domain error: time={time}, sigma={sigma}")

            if self._lognormal:
                if forward <= -self._shift:
                    raise ValueError(
                        "Cannot use lognormal SABR with beta=0 and forward+shift <= 0"
                    )
                if strike <= -self._shift:
                    raise ValueError(
                        "Cannot use lognormal SABR with beta=0 and strike+shift <= 0"
                    )

                if sigma == 0.0:
                    return max(forward - strike, 0.0)

                vol = self.lognormalvol(strike + self._shift, time, forward + self._shift, sigma)
                d0 = (np.log((forward + self._shift) / (strike + self._shift)) - 0.5 * vol * vol * time) / (vol * np.sqrt(time))
                d1 = d0 + vol * np.sqrt(time)

                return (forward + self._shift) * norm.cdf(d1) - (strike + self._shift) * norm.cdf(d0)
            else:
                if sigma == 0.0:
                    return max(forward - strike, 0.0)

                vol = self.normalvol(strike + self._shift, time, forward + self._shift, sigma)
                d = (forward - strike) / (vol * np.sqrt(time))

                return (forward - strike) * norm.cdf(d) + vol * np.sqrt(time) * norm.pdf(d)

        # General beta case
        if time <= 0.0 or forward <= -self._shift or sigma < 0.0:
            raise ValueError(
                f"SABR domain error: time={time}, forward={forward}, sigma={sigma}"
            )

        if sigma == 0.0:
            return max(forward - strike, 0.0)

        if strike <= -self._shift:
            return forward - strike

        if self._lognormal:
            vol = self.lognormalvol(strike + self._shift, time, forward + self._shift, sigma)
            d0 = (np.log((forward + self._shift) / (strike + self._shift)) - 0.5 * vol * vol * time) / (vol * np.sqrt(time))
            d1 = d0 + vol * np.sqrt(time)

            return (forward + self._shift) * norm.cdf(d1) - (strike + self._shift) * norm.cdf(d0)
        else:
            vol = self.normalvol(strike + self._shift, time, forward + self._shift, sigma)
            d = (forward - strike) / (vol * np.sqrt(time))

            value = (forward - strike) * norm.cdf(d) + vol * np.sqrt(time) * norm.pdf(d)
            return min(max(value, max(forward - strike, 0.0)), forward + self._shift)

    def vol(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate SABR implied vol for a given strike.

        Args:
            strike: Strike price
            time: Time to expiry
            forward: Forward price
            sigma: ATM vol parameter

        Returns:
            Implied lognormal volatility
        """
        if sigma == 0.0:
            return 0.0
        return self.lognormalvol(strike, time, forward, sigma)

    def correlatedsigma(
        self,
        time: float,
        oldforward: float,
        newforward: float,
        sigma: float
    ) -> float:
        """
        Calculate correlated vol after forward moves (for sticky delta).

        Used in smile dynamics calculations.
        """
        if self._beta == 0.0:
            dW = (newforward - oldforward) / sigma
        elif self._beta == 1.0:
            dW = np.log((newforward + self._shift) / (oldforward + self._shift)) / sigma
        else:
            dW = (
                (newforward + self._shift) ** (1.0 - self._beta)
                - (oldforward + self._shift) ** (1.0 - self._beta)
            ) / (1.0 - self._beta) / sigma

        return sigma * np.exp(self._alpha * self._rho * dW)

    def lawtype(self) -> str:
        if self._lognormal:
            return "SABR"
        return "SABR Normal"

    def low(self) -> Optional[float]:
        if self._beta == 0.0:
            return None
        return -self._shift

    def high(self) -> Optional[float]:
        return None

    def volguess(self, forward: float) -> float:
        if self._beta == 0.0:
            if forward <= -self._shift:
                return 0.01
            return 0.1 * (forward + self._shift)
        return 0.1 * (forward + self._shift) ** (1.0 - self._beta)

    def bound(self, nstdev: float, time: float, forward: float, sigma: float) -> float:
        if self._beta != 0.0:
            assert forward > -self._shift

        if self._beta == 0.0:
            return forward + nstdev * sigma * np.sqrt(time)
        elif self._beta == 1.0:
            return (forward + self._shift) * np.exp(nstdev * sigma * np.sqrt(time)) - self._shift
        else:
            inner = (forward + self._shift) ** (1.0 - self._beta) + nstdev * sigma * np.sqrt(time) * (1.0 - self._beta)
            return max(inner, 0.0) ** (1.0 / (1.0 - self._beta)) - self._shift

    def parameternames(self) -> List[str]:
        return ["Alpha", "Beta", "Rho", "Shift"]

    def parametervalue(self, name: str) -> float:
        name_upper = name.upper()
        if name_upper == "ALPHA":
            return self._alpha
        elif name_upper == "BETA":
            return self._beta
        elif name_upper == "RHO":
            return self._rho
        elif name_upper == "SHIFT":
            return self._shift
        raise ValueError(f"Parameter not recognized: {name}")

    def hasparameter(self, name: str) -> bool:
        return name.upper() in ["ALPHA", "BETA", "RHO", "SHIFT"]

    # Properties for parameter access
    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def beta(self) -> float:
        return self._beta

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def shift(self) -> float:
        return self._shift


def sabr(
    alpha: float,
    beta: float,
    rho: float,
    shift: float = 0.0,
    lognormal_output: bool = True
) -> SABRLaw:
    """
    Create a SABR law with given parameters.

    Args:
        alpha: Vol of vol
        beta: CEV exponent
        rho: Correlation
        shift: Forward shift
        lognormal_output: Output type

    Returns:
        SABRLaw instance
    """
    return SABRLaw(alpha, beta, rho, shift, lognormal_output)
