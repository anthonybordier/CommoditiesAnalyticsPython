"""
Heston stochastic volatility model.

Based on Cortex Finance/Law/HestonLaw.cpp

Heston Model:
    dS/S = sqrt(v) * dW_S
    dv = lambda * (v_bar - v) * dt + epsilon * sqrt(v) * dW_v
    dW_S * dW_v = rho * dt

Parameters:
    lambda (kappa): Mean reversion speed
    alpha (vol_vol): Epsilon / sqrt(v_bar) - normalized vol of vol
    rho: Correlation between spot and vol
    shift: Forward shift for negative rates
"""

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm
from typing import Optional, List
import cmath

from .base import ILaw, OptionType


class HestonLaw(ILaw):
    """
    Heston stochastic volatility pricing law.

    Implements Fourier-based pricing using Lewis or Complex probability methods.
    """

    def __init__(
        self,
        lambda_: float = 1.0,
        alpha: float = 0.5,
        rho: float = -0.7,
        shift: float = 0.0,
        integ_method: str = "lewis"
    ):
        """
        Initialize Heston law.

        Args:
            lambda_: Mean reversion speed (kappa)
            alpha: Vol of vol parameter (normalized by ATM vol)
            rho: Spot-vol correlation (-1 to 1)
            shift: Forward shift for negative rates
            integ_method: Integration method ('lewis', 'complex', or 'real')
        """
        if alpha < 0.0 or lambda_ < 0.0 or rho < -1.0 or rho > 1.0:
            raise ValueError(
                f"Heston domain error: lambda={lambda_}, alpha={alpha}, rho={rho}"
            )

        self._lambda = lambda_
        self._alpha = alpha
        self._rho = rho
        self._shift = shift
        self._integ_method = integ_method.lower()

    def _characteristic_function(
        self,
        u: complex,
        time: float,
        v_inf: float,
        v0: float,
        nu: float,
        lambda_: float,
        rho: float
    ) -> complex:
        """
        Calculate Heston characteristic function.

        Uses the Gatheral formulation for numerical stability.

        Args:
            u: Fourier variable
            time: Time to expiry
            v_inf: Long-run variance (sigma^2)
            v0: Initial variance
            nu: Vol of vol (alpha * sigma)
            lambda_: Mean reversion
            rho: Correlation

        Returns:
            Complex characteristic function value
        """
        # Gatheral notation
        gamma = 0.5 * nu * nu

        alpha = -0.5 * u * u - 0.5j * u
        beta = lambda_ - rho * nu * 1j * u

        d = cmath.sqrt(beta * beta - 4.0 * alpha * gamma)

        r_plus = (beta + d) / (2.0 * gamma)
        r_minus = (beta - d) / (2.0 * gamma)

        g = r_minus / r_plus

        exp_term = cmath.exp(-d * time)

        C = lambda_ * (r_minus * time - (1.0 / gamma) * cmath.log((1.0 - g * exp_term) / (1.0 - g)))
        D = r_minus * (1.0 - exp_term) / (1.0 - g * exp_term)

        return cmath.exp(C * v_inf + D * v0)

    def callprice_lewis(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float
    ) -> float:
        """
        Calculate call price using Lewis integral formula.

        This is the most stable formulation.
        """
        n_steps = 200
        upper_bound = 150.0

        nu = self._alpha * sigma  # vol of vol
        v_inf = sigma * sigma  # long-run variance
        v0 = v_inf  # initial variance = long-run

        x = np.log((forward + self._shift) / (strike + self._shift))

        # Gauss-Legendre quadrature points
        u_points, weights = np.polynomial.legendre.leggauss(n_steps)
        # Transform from [-1,1] to [0, upper_bound]
        u_vals = 0.5 * (u_points + 1) * upper_bound
        w_vals = 0.5 * upper_bound * weights

        integral = 0.0

        for u, w in zip(u_vals, w_vals):
            # Lewis formula uses u_complex = u - 0.5j
            alpha_c = -0.5 * (u * u + 0.25)
            beta_c = self._lambda - 0.5 * self._rho * nu - self._rho * nu * u * 1j

            gamma = 0.5 * nu * nu

            d = cmath.sqrt(beta_c * beta_c - 4.0 * alpha_c * gamma)
            r = (beta_c + d) / (2.0 * gamma)
            r_ = (beta_c - d) / (2.0 * gamma)
            g = r_ / r

            exp_dt = cmath.exp(-d * time)
            C = self._lambda * (r_ * time - (1.0 / gamma) * cmath.log((1.0 - g * exp_dt) / (1.0 - g)))
            D = r_ * (1.0 - exp_dt) / (1.0 - g * exp_dt)

            iu = 1j * u
            integrand = cmath.exp(C * v_inf + D * v0 + iu * x) / (u * u + 0.25)

            integral += w * integrand.real

        P0 = (forward + self._shift) - np.sqrt((forward + self._shift) * (strike + self._shift)) / np.pi * integral

        result = max(1e-13, P0)
        intrinsic = forward - strike
        if result < intrinsic:
            result = intrinsic + 1e-8

        return result

    def callprice_complex(
        self,
        strike: float,
        time: float,
        forward: float,
        sigma: float
    ) -> float:
        """
        Calculate call price using complex probability formulation.

        Uses two probability integrals P0 and P1.
        """
        n_steps = 200
        upper_bound = 150.0

        nu = self._alpha * sigma
        v_inf = sigma * sigma
        v0 = v_inf

        x = np.log((forward + self._shift) / (strike + self._shift))

        u_points, weights = np.polynomial.legendre.leggauss(n_steps)
        u_vals = 0.5 * (u_points + 1) * upper_bound
        w_vals = 0.5 * upper_bound * weights

        gamma = 0.5 * nu * nu

        integral0 = 0.0
        integral1 = 0.0

        for u, w in zip(u_vals, w_vals):
            # P0 probability
            alpha0 = complex(-0.5 * u * u, -0.5 * u)
            beta0 = complex(self._lambda, -self._rho * nu * u)

            d0 = cmath.sqrt(beta0 * beta0 - 4.0 * alpha0 * gamma)
            r0 = (beta0 + d0) / (2.0 * gamma)
            r0_ = (beta0 - d0) / (2.0 * gamma)
            g0 = r0_ / r0

            C0 = self._lambda * (r0_ * time - (1.0 / gamma) * cmath.log((1.0 - g0 * cmath.exp(-time * d0)) / (1.0 - g0)))
            D0 = r0_ * (1.0 - cmath.exp(-time * d0)) / (1.0 - g0 * cmath.exp(-time * d0))

            integrand0 = cmath.exp(C0 * v_inf + D0 * v0 + 1j * u * x) / (1j * u)

            # P1 probability
            alpha1 = complex(-0.5 * u * u, 0.5 * u)
            beta1 = complex(self._lambda - self._rho * nu, -self._rho * nu * u)

            d1 = cmath.sqrt(beta1 * beta1 - 4.0 * alpha1 * gamma)
            r1 = (beta1 + d1) / (2.0 * gamma)
            r1_ = (beta1 - d1) / (2.0 * gamma)
            g1 = r1_ / r1

            C1 = self._lambda * (r1_ * time - (1.0 / gamma) * cmath.log((1.0 - g1 * cmath.exp(-time * d1)) / (1.0 - g1)))
            D1 = r1_ * (1.0 - cmath.exp(-time * d1)) / (1.0 - g1 * cmath.exp(-time * d1))

            integrand1 = cmath.exp(C1 * v_inf + D1 * v0 + 1j * u * x) / (1j * u)

            integral0 += w * integrand0.real
            integral1 += w * integrand1.real

        P0 = 0.5 + (1.0 / np.pi) * integral0
        P1 = 0.5 + (1.0 / np.pi) * integral1

        result = max(1e-13, (forward + self._shift) * P1 - (strike + self._shift) * P0)
        intrinsic = forward - strike
        if result < intrinsic:
            result = intrinsic + 1e-8

        return result

    def callprice(self, strike: float, time: float, forward: float, sigma: float) -> float:
        """
        Calculate Heston call price.

        Uses the configured integration method.
        """
        if self._integ_method == "lewis":
            return self.callprice_lewis(strike, time, forward, sigma)
        elif self._integ_method == "complex":
            return self.callprice_complex(strike, time, forward, sigma)
        else:
            # Default to Lewis
            return self.callprice_lewis(strike, time, forward, sigma)

    def correlatedsigma(
        self,
        time: float,
        oldforward: float,
        newforward: float,
        sigma: float
    ) -> float:
        """
        Calculate correlated sigma after forward move.

        Used for sticky delta smile dynamics.
        """
        dW = np.log((newforward + self._shift) / (oldforward + self._shift)) / sigma
        return sigma * np.exp(self._alpha * self._rho * dW * 0.5 * (1.0 - np.exp(-self._lambda * time)) / (self._lambda * time))

    def lawtype(self) -> str:
        return "Heston"

    def low(self) -> Optional[float]:
        return -self._shift

    def high(self) -> Optional[float]:
        return None

    def volguess(self, forward: float) -> float:
        return 0.1

    def bound(self, nstdev: float, time: float, forward: float, sigma: float) -> float:
        assert forward > -self._shift
        return (forward + self._shift) * np.exp(nstdev * sigma * np.sqrt(time)) - self._shift

    def parameternames(self) -> List[str]:
        return ["Lambda", "Alpha", "Rho", "Shift", "IntegMethod"]

    def parametervalue(self, name: str) -> float:
        name_upper = name.upper()
        if name_upper == "LAMBDA":
            return self._lambda
        elif name_upper == "ALPHA":
            return self._alpha
        elif name_upper == "RHO":
            return self._rho
        elif name_upper == "SHIFT":
            return self._shift
        raise ValueError(f"Parameter not recognized: {name}")

    def hasparameter(self, name: str) -> bool:
        return name.upper() in ["LAMBDA", "ALPHA", "RHO", "SHIFT"]

    # Properties
    @property
    def lambda_(self) -> float:
        return self._lambda

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def shift(self) -> float:
        return self._shift


def heston(
    lambda_: float = 1.0,
    alpha: float = 0.5,
    rho: float = -0.7,
    shift: float = 0.0,
    integ_method: str = "lewis"
) -> HestonLaw:
    """
    Create a Heston law with given parameters.

    Args:
        lambda_: Mean reversion speed
        alpha: Vol of vol
        rho: Correlation
        shift: Forward shift
        integ_method: Integration method

    Returns:
        HestonLaw instance
    """
    return HestonLaw(lambda_, alpha, rho, shift, integ_method)
