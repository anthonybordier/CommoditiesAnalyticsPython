"""
Numerical integration routines.

Based on Cortex Math/Quad module.
"""

import numpy as np
from typing import Callable, Tuple, Optional
from scipy import integrate


def gauss_legendre(
    func: Callable[[float], float],
    a: float,
    b: float,
    n: int = 64
) -> float:
    """
    Gauss-Legendre quadrature integration.

    Args:
        func: Function to integrate
        a: Lower bound
        b: Upper bound
        n: Number of points

    Returns:
        Approximate integral value
    """
    # Get Gauss-Legendre nodes and weights
    x, w = np.polynomial.legendre.leggauss(n)

    # Transform from [-1, 1] to [a, b]
    mid = 0.5 * (b + a)
    half_length = 0.5 * (b - a)

    # Evaluate
    result = 0.0
    for xi, wi in zip(x, w):
        result += wi * func(mid + half_length * xi)

    return half_length * result


def gauss_legendre_vec(
    func: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n: int = 64
) -> float:
    """
    Vectorized Gauss-Legendre quadrature.

    Args:
        func: Vectorized function accepting and returning arrays
        a: Lower bound
        b: Upper bound
        n: Number of points

    Returns:
        Approximate integral value
    """
    x, w = np.polynomial.legendre.leggauss(n)

    mid = 0.5 * (b + a)
    half_length = 0.5 * (b - a)

    nodes = mid + half_length * x
    values = func(nodes)

    return half_length * np.sum(w * values)


def gauss_kronrod(
    func: Callable[[float], float],
    a: float,
    b: float,
    rtol: float = 1e-6,
    atol: float = 1e-6
) -> Tuple[float, float]:
    """
    Adaptive Gauss-Kronrod quadrature.

    Uses scipy's quad implementation which uses QUADPACK.

    Args:
        func: Function to integrate
        a: Lower bound
        b: Upper bound
        rtol: Relative tolerance
        atol: Absolute tolerance

    Returns:
        Tuple of (integral, error_estimate)
    """
    result, error = integrate.quad(func, a, b, epsrel=rtol, epsabs=atol)
    return result, error


def romberg_integration(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-8
) -> float:
    """
    Romberg integration.

    Uses Richardson extrapolation on the trapezoidal rule.

    Args:
        func: Function to integrate
        a: Lower bound
        b: Upper bound
        tol: Tolerance

    Returns:
        Approximate integral value
    """
    return integrate.romberg(func, a, b, tol=tol)


def trapezoid(
    func: Callable[[float], float],
    a: float,
    b: float,
    n: int = 100
) -> float:
    """
    Trapezoidal rule integration.

    Args:
        func: Function to integrate
        a: Lower bound
        b: Upper bound
        n: Number of intervals

    Returns:
        Approximate integral value
    """
    x = np.linspace(a, b, n + 1)
    y = np.array([func(xi) for xi in x])
    return np.trapz(y, x)


def fourier_integral(
    func: Callable[[complex], complex],
    k: float,
    upper_bound: float = 100.0,
    n_points: int = 200
) -> complex:
    """
    Compute Fourier integral for option pricing.

    Computes: integral from 0 to infinity of func(u) * exp(i*k*u) du

    Args:
        func: Characteristic function or integrand
        k: Fourier variable (e.g., log-strike)
        upper_bound: Upper integration limit
        n_points: Number of quadrature points

    Returns:
        Complex integral value
    """
    x, w = np.polynomial.legendre.leggauss(n_points)

    # Transform to [0, upper_bound]
    nodes = 0.5 * (x + 1) * upper_bound
    weights = 0.5 * upper_bound * w

    result = 0j
    for u, wu in zip(nodes, weights):
        result += wu * func(u) * np.exp(1j * k * u)

    return result


class AdaptiveQuadrature:
    """
    Adaptive quadrature for integrals with known difficulty regions.

    Useful for Fourier integrals where the integrand oscillates.
    """

    def __init__(self, tol: float = 1e-6, max_subdivisions: int = 50):
        """
        Initialize adaptive quadrature.

        Args:
            tol: Error tolerance
            max_subdivisions: Maximum number of interval subdivisions
        """
        self.tol = tol
        self.max_subdivisions = max_subdivisions

    def integrate(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        initial_intervals: int = 10
    ) -> Tuple[float, float]:
        """
        Perform adaptive integration.

        Args:
            func: Function to integrate
            a: Lower bound
            b: Upper bound
            initial_intervals: Initial number of intervals

        Returns:
            Tuple of (integral, estimated_error)
        """
        result, error = integrate.quad(
            func, a, b,
            epsabs=self.tol,
            epsrel=self.tol,
            limit=self.max_subdivisions
        )
        return result, error
