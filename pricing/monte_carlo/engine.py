"""
Monte Carlo pricing engine.

Based on Cortex Finance/MC/MC.cpp
"""

import numpy as np
from typing import Optional, List, Callable, Dict, Any, Union
from dataclasses import dataclass
from enum import Enum

from .path_generator import PathGenerator, BrownianBridge, SobolGenerator
from .variance_reduction import AntitheticVariates, ControlVariates


class RandomType(Enum):
    """Type of random number generator."""
    PSEUDO = "pseudo"      # Mersenne Twister pseudo-random
    SOBOL = "sobol"        # Sobol quasi-random


@dataclass
class MCResult:
    """
    Monte Carlo simulation result.

    Attributes:
        price: Estimated price
        std_error: Standard error of estimate
        n_sims: Number of simulations
        n_steps: Number of time steps
        convergence_ratio: Price / std_error (confidence measure)
        paths: Simulation paths (optional, for debugging)
        greeks: Dictionary of Greek estimates
    """
    price: float
    std_error: float
    n_sims: int
    n_steps: int
    convergence_ratio: Optional[float] = None
    paths: Optional[np.ndarray] = None
    greeks: Optional[Dict[str, float]] = None

    def __post_init__(self):
        if self.std_error > 0:
            self.convergence_ratio = abs(self.price) / self.std_error

    def confidence_interval(self, level: float = 0.95) -> tuple:
        """
        Calculate confidence interval.

        Args:
            level: Confidence level (default 95%)

        Returns:
            Tuple of (lower, upper) bounds
        """
        from scipy.stats import norm
        z = norm.ppf(0.5 + level / 2)
        margin = z * self.std_error
        return self.price - margin, self.price + margin


class MCEngine:
    """
    Monte Carlo pricing engine.

    Based on Cortex Finance/MC/MC.cpp

    Provides flexible Monte Carlo simulation for pricing derivatives.
    """

    def __init__(
        self,
        n_sims: int = 10000,
        seed: Optional[int] = None,
        random_type: RandomType = RandomType.PSEUDO,
        use_antithetic: bool = True,
        use_brownian_bridge: bool = True
    ):
        """
        Initialize Monte Carlo engine.

        Args:
            n_sims: Number of simulations
            seed: Random seed for reproducibility
            random_type: Type of random number generator
            use_antithetic: Whether to use antithetic variates
            use_brownian_bridge: Whether to use Brownian bridge construction
        """
        self.n_sims = n_sims
        self.seed = seed
        self.random_type = random_type
        self.use_antithetic = use_antithetic
        self.use_brownian_bridge = use_brownian_bridge

        self.rng = np.random.default_rng(seed)

    def price(
        self,
        model,
        payoff_func: Callable,
        times: np.ndarray,
        forward_curve,
        discount_factor: float = 1.0,
        pricing_date: float = 0.0,
        return_paths: bool = False
    ) -> MCResult:
        """
        Price a derivative using Monte Carlo simulation.

        Args:
            model: Pricing model with diffusion and reconstruction
            payoff_func: Function computing payoff from paths
            times: Array of observation times
            forward_curve: Forward price curve
            discount_factor: Discount factor to settlement
            pricing_date: Valuation date
            return_paths: Whether to return simulation paths

        Returns:
            MCResult with price and statistics
        """
        n_sims = self.n_sims
        n_steps = len(times)

        # Generate random numbers
        random_numbers = self._generate_randoms(n_sims, n_steps, model.n_factors())

        # Build paths
        paths = self._build_paths(model, times, random_numbers, forward_curve, pricing_date)

        # Compute payoffs
        payoffs = np.array([payoff_func(paths[i, :, :]) for i in range(n_sims)])

        # Apply discount
        discounted_payoffs = payoffs * discount_factor

        # Estimate price
        price = np.mean(discounted_payoffs)
        std = np.std(discounted_payoffs, ddof=1)
        std_error = std / np.sqrt(n_sims)

        result = MCResult(
            price=price,
            std_error=std_error,
            n_sims=n_sims,
            n_steps=n_steps,
            paths=paths if return_paths else None
        )

        return result

    def price_with_model_diffusion(
        self,
        model,
        reconstruction,
        payoff_func: Callable,
        times: np.ndarray,
        discount_factor: float = 1.0,
        return_paths: bool = False
    ) -> MCResult:
        """
        Price using model's diffusion and reconstruction.

        This is the main entry point for Gabillon and similar models.

        Args:
            model: Model with diffusion (e.g., Gab2CModel)
            reconstruction: Reconstruction object to convert states to prices
            payoff_func: Function computing payoff from reconstructed prices
            times: Observation times
            discount_factor: Discount factor
            return_paths: Whether to return paths

        Returns:
            MCResult with price and statistics
        """
        from models.gabillon.gab2_c import ExactDiffusion

        n_sims = self.n_sims
        n_factors = model.n_factors()
        n_states = model.n_states()

        # Create diffusion
        diffusion = ExactDiffusion(model, times)

        # Generate random numbers
        random_numbers = self._generate_randoms(n_sims, len(times) - 1, n_factors)

        # Initialize states
        states = diffusion.initialize_states(n_sims)

        # Store forward prices at each time
        forwards = np.zeros((n_sims, len(times)))
        forwards[:, 0] = reconstruction.forward(states, times[0], times[0])

        # Evolve states
        for t_idx in range(len(times) - 1):
            rnd = random_numbers[:, t_idx, :] if random_numbers.ndim == 3 else random_numbers[:, t_idx:t_idx+1]
            states = diffusion.generate_states(rnd, states, t_idx)
            forwards[:, t_idx + 1] = reconstruction.forward(states, times[t_idx + 1], times[t_idx + 1])

        # Compute payoffs
        payoffs = np.array([payoff_func(forwards[i, :]) for i in range(n_sims)])

        # Apply discount
        discounted_payoffs = payoffs * discount_factor

        # Estimate
        price = np.mean(discounted_payoffs)
        std = np.std(discounted_payoffs, ddof=1)
        std_error = std / np.sqrt(n_sims)

        return MCResult(
            price=price,
            std_error=std_error,
            n_sims=n_sims,
            n_steps=len(times),
            paths=forwards if return_paths else None
        )

    def _generate_randoms(
        self,
        n_sims: int,
        n_steps: int,
        n_factors: int
    ) -> np.ndarray:
        """
        Generate random numbers for simulation.

        Args:
            n_sims: Number of simulations
            n_steps: Number of time steps
            n_factors: Number of factors

        Returns:
            Array of shape (n_sims, n_steps, n_factors)
        """
        actual_sims = n_sims // 2 if self.use_antithetic else n_sims

        if self.random_type == RandomType.SOBOL:
            dim = n_steps * n_factors
            sobol = SobolGenerator(dim, seed=self.seed or 0)
            z = sobol.generate_normal(actual_sims)
            z = z.reshape(actual_sims, n_steps, n_factors)
        else:
            z = self.rng.standard_normal((actual_sims, n_steps, n_factors))

        if self.use_antithetic:
            z = np.vstack([z, -z])
            if n_sims % 2 == 1:
                z = z[:-1]

        return z

    def _build_paths(
        self,
        model,
        times: np.ndarray,
        random_numbers: np.ndarray,
        forward_curve,
        pricing_date: float
    ) -> np.ndarray:
        """
        Build price paths from random numbers.

        Args:
            model: Pricing model
            times: Observation times
            random_numbers: Random numbers
            forward_curve: Forward curve
            pricing_date: Pricing date

        Returns:
            Array of shape (n_sims, n_times) with prices
        """
        n_sims = random_numbers.shape[0]
        n_times = len(times)

        # Simple GBM path construction
        # For Gabillon, use the diffusion class instead

        paths = np.zeros((n_sims, n_times))

        # Initial forward
        paths[:, 0] = forward_curve.price(times[0])

        vol_func = getattr(model, 'calc_model_implied_vol', None)

        for t_idx in range(1, n_times):
            t_prev = times[t_idx - 1]
            t_curr = times[t_idx]
            dt = t_curr - t_prev

            # Get volatility
            if vol_func:
                vol = vol_func(t_curr, t_curr)
            else:
                vol = 0.2  # Default

            # Forward price at this time
            f0 = forward_curve.price(t_curr)

            # Log-normal evolution
            z = random_numbers[:, t_idx - 1, 0] if random_numbers.ndim == 3 else random_numbers[:, t_idx - 1]
            log_return = -0.5 * vol**2 * dt + vol * np.sqrt(dt) * z

            # Reconstruct from forward
            paths[:, t_idx] = f0 * np.exp(log_return)

        return paths

    def estimate_greeks(
        self,
        model,
        payoff_func: Callable,
        times: np.ndarray,
        forward_curve,
        discount_factor: float = 1.0,
        pricing_date: float = 0.0,
        fwd_bump: float = 0.01,
        vol_bump: float = 0.01
    ) -> Dict[str, float]:
        """
        Estimate Greeks using bump and revalue.

        Args:
            model: Pricing model
            payoff_func: Payoff function
            times: Observation times
            forward_curve: Forward curve
            discount_factor: Discount factor
            pricing_date: Pricing date
            fwd_bump: Relative forward bump
            vol_bump: Absolute vol bump

        Returns:
            Dictionary with Delta, Gamma, Vega
        """
        # Base price
        base = self.price(model, payoff_func, times, forward_curve,
                         discount_factor, pricing_date)

        # Forward bumped prices
        spot = forward_curve.price(times[0])
        bump = spot * fwd_bump

        fwd_up = forward_curve.shift(bump, additive=True)
        fwd_down = forward_curve.shift(-bump, additive=True)

        price_up = self.price(model, payoff_func, times, fwd_up,
                             discount_factor, pricing_date)
        price_down = self.price(model, payoff_func, times, fwd_down,
                               discount_factor, pricing_date)

        delta = (price_up.price - price_down.price) / (2 * bump)
        gamma = (price_up.price + price_down.price - 2 * base.price) / (bump**2)

        return {
            "price": base.price,
            "delta": delta,
            "gamma": gamma * spot * 0.01,  # Scale for 1% move
            "std_error": base.std_error
        }


def mc_price_european_option(
    forward: float,
    strike: float,
    vol: float,
    time: float,
    is_call: bool = True,
    n_sims: int = 10000,
    seed: Optional[int] = None
) -> MCResult:
    """
    Monte Carlo price for European option (for validation).

    Args:
        forward: Forward price
        strike: Strike price
        vol: Volatility
        time: Time to expiry
        is_call: True for call, False for put
        n_sims: Number of simulations
        seed: Random seed

    Returns:
        MCResult with price
    """
    rng = np.random.default_rng(seed)

    # Generate terminal prices
    z = rng.standard_normal(n_sims)
    s_t = forward * np.exp(-0.5 * vol**2 * time + vol * np.sqrt(time) * z)

    # Payoffs
    if is_call:
        payoffs = np.maximum(s_t - strike, 0)
    else:
        payoffs = np.maximum(strike - s_t, 0)

    price = np.mean(payoffs)
    std = np.std(payoffs, ddof=1)
    se = std / np.sqrt(n_sims)

    return MCResult(price=price, std_error=se, n_sims=n_sims, n_steps=1)
