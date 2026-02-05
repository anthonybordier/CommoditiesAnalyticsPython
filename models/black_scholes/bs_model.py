"""
Black-Scholes Commodity Model.

Based on Cortex CM/CMMdl BS_C model.

The Black-Scholes model for commodities assumes constant volatility:

    df(t,T)/f(t,T) = sigma * dW

This is a special case of Gabillon with mean_rev = 0.
"""

import numpy as np
from typing import Optional, Callable, List
from dataclasses import dataclass


@dataclass
class BSParams:
    """
    Parameters for Black-Scholes model.

    Attributes:
        vol: Constant volatility (sigma)
    """
    vol: float

    def __post_init__(self):
        if self.vol < 0:
            raise ValueError(f"Volatility must be non-negative, got {self.vol}")


class BSModel:
    """
    Black-Scholes Commodity Model.

    This is a degenerate Gabillon model with no mean reversion,
    equivalent to standard geometric Brownian motion.
    """

    def __init__(
        self,
        params: BSParams,
        pricing_date: float = 0.0
    ):
        """
        Initialize Black-Scholes model.

        Args:
            params: Model parameters (vol)
            pricing_date: Pricing date as year fraction
        """
        self.params = params
        self.pricing_date = pricing_date

        # Adjustment factors (to be calibrated)
        self._adjustment_factors: Optional[np.ndarray] = None
        self._adjustment_expiries: Optional[np.ndarray] = None

    def dt0(self, t: float) -> float:
        """Calculate time from pricing date."""
        return t - self.pricing_date

    def calc_variance(
        self,
        t_start: float,
        t_end: float,
        T: float
    ) -> float:
        """
        Calculate log-variance of forward price.

        For BS model: Var = sigma^2 * (t2 - t1)

        Args:
            t_start: Start time
            t_end: End time
            T: Forward maturity (ignored in BS)

        Returns:
            Log-variance
        """
        t1 = self.dt0(t_start)
        t2 = self.dt0(t_end)

        adj = self.get_adjustment_factor(T)
        return (adj * self.params.vol) ** 2 * (t2 - t1)

    def calc_covariance(
        self,
        t_start: float,
        t_end: float,
        T1: float,
        T2: float
    ) -> float:
        """
        Calculate log-covariance between two forwards.

        For BS model: Cov = sigma^2 * (t2 - t1) (same as variance)

        Args:
            t_start: Start time
            t_end: End time
            T1: First forward maturity
            T2: Second forward maturity

        Returns:
            Log-covariance
        """
        t1 = self.dt0(t_start)
        t2 = self.dt0(t_end)

        adj1 = self.get_adjustment_factor(T1)
        adj2 = self.get_adjustment_factor(T2)

        return adj1 * adj2 * self.params.vol ** 2 * (t2 - t1)

    def set_adjustment_factors(
        self,
        expiries: np.ndarray,
        bs_vols: np.ndarray,
        fixing_times: np.ndarray
    ) -> None:
        """
        Set adjustment factors to match market ATM volatilities.

        Args:
            expiries: Forward expiry times
            bs_vols: Market Black-Scholes ATM volatilities
            fixing_times: Option fixing times
        """
        n = len(expiries)
        self._adjustment_factors = np.zeros(n)
        self._adjustment_expiries = expiries.copy()

        for i in range(n):
            if self.params.vol > 0:
                self._adjustment_factors[i] = bs_vols[i] / self.params.vol
            else:
                self._adjustment_factors[i] = 1.0

    def get_adjustment_factor(self, expiry: float) -> float:
        """
        Get adjustment factor for a given expiry.

        Args:
            expiry: Forward expiry time

        Returns:
            Adjustment factor Lambda(T)
        """
        if self._adjustment_factors is None:
            return 1.0

        return np.interp(expiry, self._adjustment_expiries, self._adjustment_factors)

    def calc_model_implied_vol(
        self,
        fixing_date: float,
        curve_date: float
    ) -> float:
        """
        Calculate model-implied ATM volatility.

        Args:
            fixing_date: Option fixing date
            curve_date: Forward curve date (expiry)

        Returns:
            Implied Black-Scholes volatility
        """
        adj = self.get_adjustment_factor(curve_date)
        return adj * self.params.vol

    def n_factors(self) -> int:
        """Number of stochastic factors."""
        return 1

    def n_states(self) -> int:
        """Number of state variables."""
        return 1

    def factor_names(self, asset_id: str = "CM") -> List[str]:
        """Get names of factors."""
        return [f"{asset_id}_BS"]

    def factor_correlation_matrix(self) -> np.ndarray:
        """
        Get correlation matrix between factors.

        Returns:
            1x1 identity matrix
        """
        return np.array([[1.0]])


class BSExactDiffusion:
    """
    Exact diffusion for Black-Scholes Monte Carlo simulation.
    """

    def __init__(
        self,
        model: BSModel,
        dates: np.ndarray
    ):
        """
        Initialize exact diffusion.

        Args:
            model: BS model
            dates: Array of simulation dates
        """
        self.model = model
        self.dates = dates

        n_steps = len(dates) - 1
        self.stdev = np.zeros(n_steps)

        vol = model.params.vol

        for i in range(n_steps):
            t1 = model.dt0(dates[i])
            t2 = model.dt0(dates[i + 1])
            self.stdev[i] = vol * np.sqrt(t2 - t1)

    def initialize_states(self, n_sims: int) -> np.ndarray:
        """Initialize state variables to zero."""
        return np.zeros((n_sims, 1))

    def generate_states(
        self,
        random_numbers: np.ndarray,
        previous_states: np.ndarray,
        time_index: int
    ) -> np.ndarray:
        """
        Generate next state from previous state.

        Args:
            random_numbers: Random numbers (n_sims, 1)
            previous_states: Previous states (n_sims, 1)
            time_index: Time step index

        Returns:
            New states (n_sims, 1)
        """
        return previous_states + random_numbers * self.stdev[time_index]


class BSReconstruction:
    """
    Forward price reconstruction from state variables.
    """

    def __init__(self, model: BSModel, forward_curve: Callable[[float], float]):
        """
        Initialize reconstruction.

        Args:
            model: BS model
            forward_curve: Function returning forward price for given expiry
        """
        self.model = model
        self.forward_curve = forward_curve

    def forward(
        self,
        states: np.ndarray,
        start_time: float,
        end_time: float
    ) -> np.ndarray:
        """
        Reconstruct forward prices from states.

        Args:
            states: State variables (n_sims, 1)
            start_time: Fixing time
            end_time: Expiry time

        Returns:
            Forward prices (n_sims,)
        """
        fwd = self.forward_curve(end_time)
        adj = self.model.get_adjustment_factor(end_time)
        t = self.model.dt0(start_time)
        vol = adj * self.model.params.vol

        # Variance up to fixing
        var = vol ** 2 * t

        return fwd * np.exp(-0.5 * var + states[:, 0])
