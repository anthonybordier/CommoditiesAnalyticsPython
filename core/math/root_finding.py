"""
Root finding algorithms.

Based on Cortex Math/Solver module.
"""

import numpy as np
from typing import Callable, Optional, Tuple
from scipy import optimize


def brent(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    maxiter: int = 100
) -> float:
    """
    Brent's method for root finding.

    Finds x such that func(x) = 0 in the interval [a, b].

    Args:
        func: Function whose root is sought
        a: Lower bracket
        b: Upper bracket
        tol: Tolerance for convergence
        maxiter: Maximum iterations

    Returns:
        Root of func in [a, b]

    Raises:
        ValueError: If function has same sign at a and b
    """
    return optimize.brentq(func, a, b, xtol=tol, maxiter=maxiter)


def brent_with_bracket(
    func: Callable[[float], float],
    x0: float,
    factor: float = 2.0,
    tol: float = 1e-10,
    maxiter: int = 100
) -> float:
    """
    Brent's method with automatic bracket finding.

    Starts from x0 and expands to find a bracket, then applies Brent.

    Args:
        func: Function whose root is sought
        x0: Initial guess
        factor: Factor to expand bracket
        tol: Tolerance for convergence
        maxiter: Maximum iterations for bracket search

    Returns:
        Root of func
    """
    result = optimize.brentq(
        func, *optimize.brentq.__wrapped__(func, x0, factor),
        xtol=tol
    )
    return result


def newton(
    func: Callable[[float], float],
    x0: float,
    fprime: Optional[Callable[[float], float]] = None,
    tol: float = 1e-10,
    maxiter: int = 100
) -> float:
    """
    Newton-Raphson method for root finding.

    Args:
        func: Function whose root is sought
        x0: Initial guess
        fprime: Derivative of func (if None, uses numerical derivative)
        tol: Tolerance for convergence
        maxiter: Maximum iterations

    Returns:
        Root of func near x0
    """
    return optimize.newton(func, x0, fprime=fprime, tol=tol, maxiter=maxiter)


def secant(
    func: Callable[[float], float],
    x0: float,
    x1: float,
    tol: float = 1e-10,
    maxiter: int = 100
) -> float:
    """
    Secant method for root finding.

    Args:
        func: Function whose root is sought
        x0, x1: Two initial points
        tol: Tolerance for convergence
        maxiter: Maximum iterations

    Returns:
        Root of func
    """
    return optimize.newton(func, x0, x1=x1, tol=tol, maxiter=maxiter)


def bisect(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    maxiter: int = 100
) -> float:
    """
    Bisection method for root finding.

    Args:
        func: Function whose root is sought
        a: Lower bracket
        b: Upper bracket
        tol: Tolerance for convergence
        maxiter: Maximum iterations

    Returns:
        Root of func in [a, b]
    """
    return optimize.bisect(func, a, b, xtol=tol, maxiter=maxiter)


def find_bracket(
    func: Callable[[float], float],
    x0: float,
    factor: float = 1.6,
    max_tries: int = 50
) -> Tuple[float, float]:
    """
    Find a bracket [a, b] where func(a) and func(b) have opposite signs.

    Args:
        func: Function to bracket
        x0: Starting point
        factor: Factor to expand search
        max_tries: Maximum attempts

    Returns:
        Tuple (a, b) where func(a)*func(b) < 0

    Raises:
        RuntimeError: If no bracket found
    """
    a = x0
    b = x0 * factor if x0 != 0 else 1.0

    fa = func(a)
    fb = func(b)

    for _ in range(max_tries):
        if fa * fb < 0:
            return (a, b) if a < b else (b, a)

        if abs(fa) < abs(fb):
            a = a - factor * (b - a)
            fa = func(a)
        else:
            b = b + factor * (b - a)
            fb = func(b)

    raise RuntimeError(f"Could not find bracket starting from {x0}")


def ridders(
    func: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-10,
    maxiter: int = 100
) -> float:
    """
    Ridders' method for root finding.

    A variant of false position that has quadratic convergence.

    Args:
        func: Function whose root is sought
        a: Lower bracket
        b: Upper bracket
        tol: Tolerance
        maxiter: Maximum iterations

    Returns:
        Root of func in [a, b]
    """
    return optimize.ridder(func, a, b, xtol=tol, maxiter=maxiter)
