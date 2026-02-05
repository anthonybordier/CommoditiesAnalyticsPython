"""
Optimization algorithms.

Based on Cortex Finance/RC/Minimize module.
"""

import numpy as np
from typing import Callable, Optional, List, Tuple, Union
from scipy import optimize


def simplex_minimize(
    func: Callable[[np.ndarray], float],
    x0: np.ndarray,
    tol: float = 1e-6,
    maxiter: int = 1000
) -> Tuple[np.ndarray, float]:
    """
    Nelder-Mead simplex minimization.

    Good for derivative-free optimization of smooth functions.

    Args:
        func: Objective function to minimize
        x0: Initial guess
        tol: Tolerance for convergence
        maxiter: Maximum iterations

    Returns:
        Tuple of (optimal_x, optimal_value)
    """
    result = optimize.minimize(
        func, x0,
        method='Nelder-Mead',
        options={'xatol': tol, 'fatol': tol, 'maxiter': maxiter}
    )
    return result.x, result.fun


def minimize(
    func: Callable[[np.ndarray], float],
    x0: np.ndarray,
    method: str = 'L-BFGS-B',
    bounds: Optional[List[Tuple[Optional[float], Optional[float]]]] = None,
    tol: float = 1e-6,
    maxiter: int = 1000,
    jac: Optional[Union[Callable, bool]] = None
) -> Tuple[np.ndarray, float]:
    """
    General-purpose minimization.

    Args:
        func: Objective function to minimize
        x0: Initial guess
        method: Optimization method ('L-BFGS-B', 'SLSQP', 'trust-constr', etc.)
        bounds: Optional bounds for each variable
        tol: Tolerance for convergence
        maxiter: Maximum iterations
        jac: Jacobian (gradient) function, or True for finite differences

    Returns:
        Tuple of (optimal_x, optimal_value)
    """
    result = optimize.minimize(
        func, x0,
        method=method,
        bounds=bounds,
        jac=jac,
        options={'maxiter': maxiter},
        tol=tol
    )
    return result.x, result.fun


def least_squares(
    residuals: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    tol: float = 1e-6,
    maxiter: int = 1000
) -> Tuple[np.ndarray, float]:
    """
    Nonlinear least squares optimization.

    Minimizes sum of squares of residuals.

    Args:
        residuals: Function returning residuals vector
        x0: Initial guess
        bounds: (lower_bounds, upper_bounds) arrays
        tol: Tolerance
        maxiter: Maximum iterations

    Returns:
        Tuple of (optimal_x, sum_of_squares)
    """
    if bounds is None:
        bounds = (-np.inf, np.inf)

    result = optimize.least_squares(
        residuals, x0,
        bounds=bounds,
        ftol=tol,
        xtol=tol,
        max_nfev=maxiter
    )
    return result.x, np.sum(result.fun ** 2)


def bounded_minimize_1d(
    func: Callable[[float], float],
    bounds: Tuple[float, float],
    tol: float = 1e-6
) -> Tuple[float, float]:
    """
    Minimize a scalar function over a bounded interval.

    Uses golden section search with parabolic interpolation.

    Args:
        func: Scalar function to minimize
        bounds: (lower, upper) bounds
        tol: Tolerance

    Returns:
        Tuple of (optimal_x, optimal_value)
    """
    result = optimize.minimize_scalar(
        func,
        bounds=bounds,
        method='bounded',
        options={'xatol': tol}
    )
    return result.x, result.fun


class CalibratorObjective:
    """
    Helper class for building calibration objective functions.

    Tracks function evaluations and handles weighted residuals.
    """

    def __init__(
        self,
        targets: np.ndarray,
        weights: Optional[np.ndarray] = None
    ):
        """
        Initialize calibrator objective.

        Args:
            targets: Target values to match
            weights: Optional weights for residuals
        """
        self.targets = np.asarray(targets)
        self.weights = np.ones_like(self.targets) if weights is None else np.asarray(weights)
        self.n_calls = 0

    def __call__(
        self,
        model_func: Callable[[np.ndarray], np.ndarray],
        params: np.ndarray
    ) -> float:
        """
        Evaluate weighted sum of squared residuals.

        Args:
            model_func: Function that takes params and returns model values
            params: Current parameter values

        Returns:
            Weighted sum of squared residuals
        """
        self.n_calls += 1
        model_values = model_func(params)
        residuals = (model_values - self.targets) * self.weights
        return np.sum(residuals ** 2)

    def residuals(
        self,
        model_func: Callable[[np.ndarray], np.ndarray],
        params: np.ndarray
    ) -> np.ndarray:
        """
        Return weighted residuals vector.

        Args:
            model_func: Function that takes params and returns model values
            params: Current parameter values

        Returns:
            Weighted residuals array
        """
        self.n_calls += 1
        model_values = model_func(params)
        return (model_values - self.targets) * self.weights
