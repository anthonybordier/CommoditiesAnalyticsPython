"""
Path generation for Monte Carlo simulation.

Based on Cortex Finance/MC/BrownianBridge.h
"""

import numpy as np
from typing import Optional, List, Callable
from scipy import linalg


class PathGenerator:
    """
    Generate correlated Brownian motion paths.

    Based on Cortex Finance/MC path generation.
    """

    def __init__(
        self,
        n_factors: int,
        correlation_matrix: Optional[np.ndarray] = None,
        seed: Optional[int] = None
    ):
        """
        Initialize path generator.

        Args:
            n_factors: Number of correlated factors
            correlation_matrix: Factor correlation matrix
            seed: Random seed for reproducibility
        """
        self.n_factors = n_factors
        self.rng = np.random.default_rng(seed)

        if correlation_matrix is None:
            self.correlation = np.eye(n_factors)
        else:
            self.correlation = np.array(correlation_matrix)
            if self.correlation.shape != (n_factors, n_factors):
                raise ValueError("Correlation matrix shape mismatch")

        # Cholesky decomposition for correlated samples
        self.cholesky = linalg.cholesky(self.correlation, lower=True)

    def generate_increments(
        self,
        n_sims: int,
        n_steps: int,
        dt: float = 1.0
    ) -> np.ndarray:
        """
        Generate correlated Brownian increments.

        Args:
            n_sims: Number of simulations
            n_steps: Number of time steps
            dt: Time step size

        Returns:
            Array of shape (n_sims, n_steps, n_factors) with correlated increments
        """
        # Generate independent standard normals
        z = self.rng.standard_normal((n_sims, n_steps, self.n_factors))

        # Apply Cholesky to correlate
        # dW = L @ z * sqrt(dt)
        sqrt_dt = np.sqrt(dt)
        dw = np.einsum('ij,skj->ski', self.cholesky, z) * sqrt_dt

        return dw

    def generate_paths(
        self,
        n_sims: int,
        times: np.ndarray,
        initial: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate Brownian motion paths at specified times.

        Args:
            n_sims: Number of simulations
            times: Array of times (including t=0)
            initial: Initial values (defaults to 0)

        Returns:
            Array of shape (n_sims, n_times, n_factors) with cumulative paths
        """
        n_times = len(times)

        if initial is None:
            initial = np.zeros(self.n_factors)

        # Generate increments between consecutive times
        paths = np.zeros((n_sims, n_times, self.n_factors))
        paths[:, 0, :] = initial

        for i in range(1, n_times):
            dt = times[i] - times[i-1]
            dw = self.generate_increments(n_sims, 1, dt).squeeze(axis=1)
            paths[:, i, :] = paths[:, i-1, :] + dw

        return paths


class BrownianBridge:
    """
    Brownian bridge path construction.

    Based on Cortex Finance/MC/BrownianBridge.h

    Constructs Brownian paths using bridge technique which allows
    for better convergence with quasi-random sequences and enables
    stratified sampling.
    """

    def __init__(
        self,
        times: np.ndarray,
        seed: Optional[int] = None
    ):
        """
        Initialize Brownian bridge.

        Args:
            times: Array of times (excluding t=0)
            seed: Random seed
        """
        self.times = np.array(times)
        self.n_steps = len(times)
        self.rng = np.random.default_rng(seed)

        # Build bridge indices
        self._build_bridge()

    def _build_bridge(self):
        """Build bridge construction indices."""
        n = self.n_steps

        # Bridge construction order and weights
        self.bridge_index = []
        self.left_index = []
        self.right_index = []
        self.left_weight = []
        self.right_weight = []
        self.stddev = []

        # Start with the final point
        self.bridge_index.append(n - 1)
        self.left_index.append(-1)  # -1 means origin
        self.right_index.append(-1)
        self.left_weight.append(0.0)
        self.right_weight.append(0.0)
        self.stddev.append(np.sqrt(self.times[n-1]))

        # Recursively bisect
        self._bisect(0, n - 1)

    def _bisect(self, left: int, right: int):
        """Recursively bisect interval."""
        if right - left <= 1:
            return

        mid = (left + right) // 2

        t_left = 0.0 if left < 0 else self.times[left]
        t_mid = self.times[mid]
        t_right = self.times[right]

        dt_left = t_mid - t_left
        dt_right = t_right - t_mid
        dt_total = t_right - t_left

        # Bridge weights
        w_left = dt_right / dt_total
        w_right = dt_left / dt_total
        std = np.sqrt(dt_left * dt_right / dt_total)

        self.bridge_index.append(mid)
        self.left_index.append(left)
        self.right_index.append(right)
        self.left_weight.append(w_left)
        self.right_weight.append(w_right)
        self.stddev.append(std)

        # Recurse
        self._bisect(left, mid)
        self._bisect(mid, right)

    def generate_paths(
        self,
        n_sims: int,
        random_numbers: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate Brownian paths using bridge construction.

        Args:
            n_sims: Number of simulations
            random_numbers: Pre-generated random numbers (n_sims, n_steps)
                          If None, generates standard normal

        Returns:
            Array of shape (n_sims, n_steps) with Brownian paths
        """
        if random_numbers is None:
            random_numbers = self.rng.standard_normal((n_sims, self.n_steps))

        paths = np.zeros((n_sims, self.n_steps))

        for i in range(len(self.bridge_index)):
            idx = self.bridge_index[i]
            left = self.left_index[i]
            right = self.right_index[i]
            w_left = self.left_weight[i]
            w_right = self.right_weight[i]
            std = self.stddev[i]

            # Get left and right values
            left_val = 0.0 if left < 0 else paths[:, left]
            right_val = 0.0 if right < 0 else paths[:, right]

            # Bridge interpolation + random component
            paths[:, idx] = w_left * left_val + w_right * right_val + std * random_numbers[:, i]

        return paths

    def generate_correlated_paths(
        self,
        n_sims: int,
        n_factors: int,
        cholesky: np.ndarray,
        random_numbers: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate correlated Brownian paths using bridge.

        Args:
            n_sims: Number of simulations
            n_factors: Number of factors
            cholesky: Cholesky decomposition of correlation matrix
            random_numbers: Pre-generated random numbers (n_sims, n_steps, n_factors)

        Returns:
            Array of shape (n_sims, n_steps, n_factors)
        """
        if random_numbers is None:
            random_numbers = self.rng.standard_normal((n_sims, self.n_steps, n_factors))

        # Generate independent paths
        paths = np.zeros((n_sims, self.n_steps, n_factors))

        for f in range(n_factors):
            paths[:, :, f] = self.generate_paths(n_sims, random_numbers[:, :, f])

        # Apply correlation via Cholesky
        correlated = np.einsum('ij,skj->ski', cholesky, paths)

        return correlated


class SobolGenerator:
    """
    Sobol quasi-random sequence generator.

    Based on Cortex Math/Rand/NRSobol.h

    Quasi-random sequences provide better coverage than pseudo-random
    numbers, leading to faster convergence in Monte Carlo simulations.
    """

    def __init__(self, dimension: int, seed: int = 0):
        """
        Initialize Sobol generator.

        Args:
            dimension: Number of dimensions
            seed: Skip first 'seed' points
        """
        try:
            from scipy.stats import qmc
            self.engine = qmc.Sobol(d=dimension, scramble=True, seed=seed)
            self._has_scipy_sobol = True
        except ImportError:
            self._has_scipy_sobol = False
            self.dimension = dimension
            self.rng = np.random.default_rng(seed)

    def generate(self, n_samples: int) -> np.ndarray:
        """
        Generate Sobol sequence.

        Args:
            n_samples: Number of samples

        Returns:
            Array of shape (n_samples, dimension) with values in [0, 1)
        """
        if self._has_scipy_sobol:
            return self.engine.random(n_samples)
        else:
            # Fallback to pseudo-random
            return self.rng.random((n_samples, self.dimension))

    def generate_normal(self, n_samples: int) -> np.ndarray:
        """
        Generate standard normal samples from Sobol sequence.

        Args:
            n_samples: Number of samples

        Returns:
            Array of shape (n_samples, dimension) with standard normal values
        """
        from scipy.stats import norm
        uniform = self.generate(n_samples)
        # Avoid extreme values that cause issues with inverse CDF
        uniform = np.clip(uniform, 1e-10, 1 - 1e-10)
        return norm.ppf(uniform)
