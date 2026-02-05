"""
Variance reduction techniques for Monte Carlo simulation.

Based on Cortex Finance/MC/VarianceReduction.h
"""

import numpy as np
from typing import Optional, Callable, Tuple


class AntitheticVariates:
    """
    Antithetic variates variance reduction.

    For each random sample Z, also use -Z. This creates negative
    correlation between pairs, reducing variance if payoff is monotonic.

    Based on Cortex Finance/MC/VarianceReduction.h
    """

    def __init__(self, base_generator: Callable):
        """
        Initialize antithetic variates wrapper.

        Args:
            base_generator: Function that generates random samples
        """
        self.base_generator = base_generator

    def generate(self, n_samples: int, *args, **kwargs) -> np.ndarray:
        """
        Generate samples with antithetic pairs.

        Args:
            n_samples: Number of samples (will generate n_samples/2 pairs)
            *args, **kwargs: Passed to base generator

        Returns:
            Array of samples including antithetic pairs
        """
        # Generate half the samples
        n_half = (n_samples + 1) // 2
        z = self.base_generator(n_half, *args, **kwargs)

        # Create antithetic pairs
        z_anti = -z

        # Combine
        if n_samples % 2 == 0:
            return np.vstack([z, z_anti])
        else:
            return np.vstack([z, z_anti[:-1]])

    @staticmethod
    def estimate_with_antithetic(
        payoffs_original: np.ndarray,
        payoffs_antithetic: np.ndarray
    ) -> Tuple[float, float]:
        """
        Estimate mean and standard error using antithetic pairs.

        Args:
            payoffs_original: Payoffs from original samples
            payoffs_antithetic: Payoffs from antithetic samples

        Returns:
            Tuple of (mean estimate, standard error)
        """
        # Average each pair
        pair_means = 0.5 * (payoffs_original + payoffs_antithetic)

        mean = np.mean(pair_means)
        std = np.std(pair_means, ddof=1)
        se = std / np.sqrt(len(pair_means))

        return mean, se


class ControlVariates:
    """
    Control variates variance reduction.

    Uses a correlated variable with known mean to reduce variance.
    Common controls: forward price, geometric average, European option.

    Based on Cortex Finance/MC/VarianceReduction.h
    """

    def __init__(
        self,
        control_func: Callable[[np.ndarray], np.ndarray],
        control_mean: float
    ):
        """
        Initialize control variate.

        Args:
            control_func: Function that computes control variate from paths
            control_mean: Known expected value of control
        """
        self.control_func = control_func
        self.control_mean = control_mean
        self._optimal_beta = None

    def estimate(
        self,
        payoffs: np.ndarray,
        paths: np.ndarray,
        use_optimal_beta: bool = True
    ) -> Tuple[float, float, float]:
        """
        Estimate mean with control variate adjustment.

        Args:
            payoffs: Payoff samples
            paths: Simulation paths
            use_optimal_beta: If True, compute optimal beta

        Returns:
            Tuple of (adjusted mean, standard error, beta)
        """
        # Compute control variate values
        control = self.control_func(paths)

        if use_optimal_beta:
            # Optimal beta = Cov(payoff, control) / Var(control)
            cov = np.cov(payoffs, control)[0, 1]
            var_control = np.var(control, ddof=1)
            beta = cov / var_control if var_control > 0 else 0.0
            self._optimal_beta = beta
        else:
            beta = self._optimal_beta if self._optimal_beta is not None else 1.0

        # Adjusted payoffs
        adjusted = payoffs - beta * (control - self.control_mean)

        mean = np.mean(adjusted)
        std = np.std(adjusted, ddof=1)
        se = std / np.sqrt(len(payoffs))

        return mean, se, beta


class ImportanceSampling:
    """
    Importance sampling variance reduction.

    Shifts the sampling distribution to sample more from regions
    that contribute most to the expected value.

    Based on Cortex Finance/MC importance sampling concepts.
    """

    def __init__(self, shift: np.ndarray):
        """
        Initialize importance sampling with drift shift.

        For option pricing, common to shift toward the strike region.

        Args:
            shift: Drift shift vector (per time step or single value)
        """
        self.shift = np.atleast_1d(shift)

    def generate_shifted(
        self,
        base_samples: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate shifted samples and likelihood ratios.

        Args:
            base_samples: Standard normal samples

        Returns:
            Tuple of (shifted samples, likelihood ratios)
        """
        # Shift samples: Z' = Z + shift
        shifted = base_samples + self.shift

        # Likelihood ratio: exp(-shift * Z - 0.5 * shift^2)
        # For vector shift, this is product over dimensions
        if base_samples.ndim == 1:
            lr = np.exp(-self.shift * base_samples - 0.5 * self.shift**2)
        else:
            # Sum over dimensions
            lr = np.exp(np.sum(-self.shift * base_samples - 0.5 * self.shift**2, axis=-1))

        return shifted, lr

    def estimate(
        self,
        payoffs: np.ndarray,
        likelihood_ratios: np.ndarray
    ) -> Tuple[float, float]:
        """
        Estimate mean with importance sampling correction.

        Args:
            payoffs: Payoffs computed from shifted samples
            likelihood_ratios: Likelihood ratios

        Returns:
            Tuple of (corrected mean, standard error)
        """
        # Corrected payoffs
        corrected = payoffs * likelihood_ratios

        mean = np.mean(corrected)
        std = np.std(corrected, ddof=1)
        se = std / np.sqrt(len(payoffs))

        return mean, se

    @classmethod
    def optimal_shift_european_call(
        cls,
        forward: float,
        strike: float,
        vol: float,
        time: float
    ) -> "ImportanceSampling":
        """
        Create importance sampling with optimal shift for European call.

        Shifts toward the region where the option is in the money.

        Args:
            forward: Forward price
            strike: Strike price
            vol: Volatility
            time: Time to expiry

        Returns:
            ImportanceSampling instance with optimal shift
        """
        # Optimal shift pushes distribution toward strike
        d1 = (np.log(forward / strike) + 0.5 * vol**2 * time) / (vol * np.sqrt(time))

        # Shift to make d1 = 0 (ATM equivalent)
        shift = -d1

        return cls(shift)


class StratifiedSampling:
    """
    Stratified sampling variance reduction.

    Divides the sampling space into strata and ensures
    samples are drawn from each stratum.

    Based on general Monte Carlo stratification techniques.
    """

    def __init__(self, n_strata: int, seed: Optional[int] = None):
        """
        Initialize stratified sampling.

        Args:
            n_strata: Number of strata per dimension
            seed: Random seed
        """
        self.n_strata = n_strata
        self.rng = np.random.default_rng(seed)

    def generate_stratified_uniform(
        self,
        n_samples: int
    ) -> np.ndarray:
        """
        Generate stratified uniform samples.

        Args:
            n_samples: Total number of samples

        Returns:
            Array of stratified uniform samples in [0, 1)
        """
        samples_per_stratum = n_samples // self.n_strata
        extra = n_samples % self.n_strata

        samples = []
        for i in range(self.n_strata):
            n = samples_per_stratum + (1 if i < extra else 0)
            # Random samples within stratum
            u = (i + self.rng.random(n)) / self.n_strata
            samples.extend(u)

        return np.array(samples)

    def generate_stratified_normal(
        self,
        n_samples: int
    ) -> np.ndarray:
        """
        Generate stratified standard normal samples.

        Args:
            n_samples: Total number of samples

        Returns:
            Array of stratified normal samples
        """
        from scipy.stats import norm
        u = self.generate_stratified_uniform(n_samples)
        u = np.clip(u, 1e-10, 1 - 1e-10)
        return norm.ppf(u)
