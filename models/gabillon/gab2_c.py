"""
Gabillon 2-Factor Commodity Model.

Based on Cortex CM/CMMdl/Gab2_C.cpp and CMMdlNonComp.cpp

The Gabillon 2-factor model describes the dynamics of commodity forward prices
using two stochastic factors:

    df(t,T)/f(t,T) = Lambda(T) * [
        sigma_long * (1 - exp(-kappa*(T-t))) * dW_long +
        sigma_short * exp(-kappa*(T-t)) * dW_short
    ]

where:
    - f(t,T): forward price at time t for delivery at T
    - kappa: mean reversion rate
    - sigma_long: long-term volatility factor
    - sigma_short: short-term volatility factor
    - Lambda(T): adjustment factor to match market ATM volatilities
    - rho: correlation between short and long factors

The model captures:
- Mean reversion in commodity prices
- Term structure of volatility (Samuelson effect)
- Correlation between contracts
"""

import numpy as np
from typing import Optional, Tuple, List, Callable
from dataclasses import dataclass


@dataclass
class Gab2CParams:
    """
    Parameters for the Gabillon 2-factor model.

    Attributes:
        mean_rev: Mean reversion rate (kappa)
        vol_short: Short-term volatility (sigma_short)
        vol_long: Long-term volatility (sigma_long)
        corr: Correlation between short and long factors (rho)
    """
    mean_rev: float
    vol_short: float
    vol_long: float
    corr: float

    def __post_init__(self):
        """Validate parameters."""
        if self.mean_rev < 0:
            raise ValueError(f"Mean reversion must be non-negative, got {self.mean_rev}")
        if self.vol_short < 0:
            raise ValueError(f"Short vol must be non-negative, got {self.vol_short}")
        if self.vol_long < 0:
            raise ValueError(f"Long vol must be non-negative, got {self.vol_long}")
        if not -1 <= self.corr <= 1:
            raise ValueError(f"Correlation must be in [-1, 1], got {self.corr}")


def gab2_covariance(
    t1: float,
    t2: float,
    T1: float,
    T2: float,
    mean_rev: float,
    corr: float,
    sigma_short: float,
    sigma_long: float
) -> float:
    """
    Calculate log-covariance between two forwards in the Gabillon 2-factor model.

    Computes Cov[ln(F(t2,T1)), ln(F(t2,T2))] - Cov[ln(F(t1,T1)), ln(F(t1,T2))]

    Based on Cortex CM/CMMdl/CMMdlNonComp.cpp:calcGab2CoVar

    Args:
        t1: Start time for covariance calculation
        t2: End time for covariance calculation
        T1: Maturity of first forward
        T2: Maturity of second forward
        mean_rev: Mean reversion rate (kappa)
        corr: Correlation between short and long factors
        sigma_short: Short-term volatility
        sigma_long: Long-term volatility

    Returns:
        Log-covariance between the two forwards

    Formula:
        If mr > 0:
            (s1+s2-2*cross)*X1*X2*((x2^2-x1^2)/(2*mr)) +
            (cross-s2)*(X1+X2)*((x2-x1)/mr) + s2*dt

        where:
            s1 = sigma_short^2
            s2 = sigma_long^2
            cross = corr * sigma_short * sigma_long
            x1 = exp(mr*t1), x2 = exp(mr*t2)
            X1 = exp(-mr*T1), X2 = exp(-mr*T2)
    """
    if t1 > t2:
        raise ValueError("Covariance start time cannot be larger than end time")

    if min(T1, T2) < t2 - 0.1/365:
        raise ValueError("Covariance end time cannot be larger than smaller contract maturity")

    s1 = sigma_short * sigma_short
    dt = t2 - t1

    if mean_rev > 0:
        s2 = sigma_long * sigma_long
        cross = corr * sigma_short * sigma_long

        x2 = np.exp(mean_rev * t2)
        x1 = np.exp(mean_rev * t1)

        x1sq = x1 * x1
        x2sq = x2 * x2

        X1 = np.exp(-mean_rev * T1)
        X2 = np.exp(-mean_rev * T2)

        result = ((s1 + s2 - 2*cross) * X1 * X2 * ((x2sq - x1sq) / (2 * mean_rev)) +
                  (cross - s2) * (X1 + X2) * ((x2 - x1) / mean_rev) +
                  s2 * dt)
        return result
    else:
        # Default to Black-Scholes (no mean reversion)
        return s1 * dt


def gab2_variance(
    t1: float,
    t2: float,
    T: float,
    mean_rev: float,
    corr: float,
    sigma_short: float,
    sigma_long: float
) -> float:
    """
    Calculate log-variance of a forward in the Gabillon 2-factor model.

    Computes Var[ln(F(t2,T))] - Var[ln(F(t1,T))]

    Based on Cortex CM/CMMdl/CMMdlNonComp.h:calcGab2Var

    This is a special case of covariance with T1 = T2 = T.

    Args:
        t1: Start time for variance calculation
        t2: End time for variance calculation
        T: Forward maturity
        mean_rev: Mean reversion rate (kappa)
        corr: Correlation between short and long factors
        sigma_short: Short-term volatility
        sigma_long: Long-term volatility

    Returns:
        Log-variance of the forward
    """
    return gab2_covariance(t1, t2, T, T, mean_rev, corr, sigma_short, sigma_long)


def gab2_correlation_matrix(
    dt: float,
    contracts: np.ndarray,
    params: Gab2CParams,
    time_to_maturity_func: Optional[Callable[[float], float]] = None
) -> np.ndarray:
    """
    Calculate correlation matrix for a set of contracts.

    Args:
        dt: Horizon for correlation calculation
        contracts: Array of contract identifiers (e.g., months)
        params: Gabillon model parameters
        time_to_maturity_func: Function to convert contract to maturity.
                               If None, uses (contract - 0.5) / 12 as years.

    Returns:
        Correlation matrix between contracts
    """
    n = len(contracts)

    if time_to_maturity_func is None:
        def time_to_maturity_func(c):
            return (c - 0.5) / 12

    cov = np.zeros((n, n))

    for i, ci in enumerate(contracts):
        Ti = time_to_maturity_func(ci)
        for j, cj in enumerate(contracts):
            Tj = time_to_maturity_func(cj)
            cov[i, j] = gab2_covariance(
                0, dt, Ti, Tj,
                params.mean_rev, params.corr,
                params.vol_short, params.vol_long
            )

    # Convert covariance to correlation
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)

    return corr


class Gab2CModel:
    """
    Gabillon 2-Factor Commodity Model.

    Based on Cortex CM/CMMdl/Gab2_C.cpp:CMModel_Gab2_C

    This model describes the evolution of commodity forward prices using
    two correlated stochastic factors with mean reversion.
    """

    COV_DATA_SIZE = 2

    def __init__(
        self,
        params: Gab2CParams,
        pricing_date: float = 0.0
    ):
        """
        Initialize Gabillon 2-factor model.

        Args:
            params: Model parameters (mean_rev, vol_short, vol_long, corr)
            pricing_date: Pricing date as year fraction
        """
        self.params = params
        self.pricing_date = pricing_date

        # Auxiliary coefficients
        if params.mean_rev > 0:
            zeta = params.vol_short / params.vol_long
            self._c1 = params.corr * zeta / params.mean_rev
            self._c2 = zeta * zeta / (2.0 * params.mean_rev)
        else:
            self._c1 = 0.0
            self._c2 = 0.0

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

        Args:
            t_start: Start time
            t_end: End time
            T: Forward maturity

        Returns:
            Log-variance
        """
        t1 = self.dt0(t_start)
        t2 = self.dt0(t_end)
        T_adj = self.dt0(T) if T > self.pricing_date else T

        return gab2_variance(
            t1, t2, T_adj,
            self.params.mean_rev, self.params.corr,
            self.params.vol_short, self.params.vol_long
        )

    def calc_covariance(
        self,
        t_start: float,
        t_end: float,
        T1: float,
        T2: float
    ) -> float:
        """
        Calculate log-covariance between two forwards.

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
        T1_adj = self.dt0(T1) if T1 > self.pricing_date else T1
        T2_adj = self.dt0(T2) if T2 > self.pricing_date else T2

        return gab2_covariance(
            t1, t2, T1_adj, T2_adj,
            self.params.mean_rev, self.params.corr,
            self.params.vol_short, self.params.vol_long
        )

    def set_adjustment_factors(
        self,
        expiries: np.ndarray,
        bs_vols: np.ndarray,
        fixing_times: np.ndarray
    ) -> None:
        """
        Set adjustment factors to match market ATM volatilities.

        Based on Cortex Gab2_C.cpp:resetVol

        Args:
            expiries: Forward expiry times
            bs_vols: Market Black-Scholes ATM volatilities
            fixing_times: Option fixing times
        """
        n = len(expiries)
        self._adjustment_factors = np.zeros(n)
        self._adjustment_expiries = expiries.copy()

        for i in range(n):
            T = self.dt0(expiries[i])
            t2 = self.dt0(fixing_times[i])

            if t2 < 0:
                raise ValueError(f"Fixing date must be >= pricing date")

            var = gab2_variance(
                0, t2, T,
                self.params.mean_rev, self.params.corr,
                self.params.vol_short, self.params.vol_long
            )

            if var > 0:
                self._adjustment_factors[i] = np.sqrt(bs_vols[i]**2 * t2 / var)
            else:
                self._adjustment_factors[i] = 1.0

    def get_adjustment_factor(self, expiry: float) -> float:
        """
        Get adjustment factor for a given expiry.

        Uses linear interpolation between calibrated points.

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
        adj_factor = self.get_adjustment_factor(curve_date)
        T = self.dt0(curve_date)
        t2 = self.dt0(fixing_date)

        log_var = adj_factor**2 * gab2_variance(
            0, t2, T,
            self.params.mean_rev, self.params.corr,
            self.params.vol_short, self.params.vol_long
        )

        return np.sqrt(log_var / t2)

    def get_gab2c_info(
        self,
        fixing: float,
        expiry: float,
        forward: float
    ) -> Tuple[float, float, float, float]:
        """
        Get Gabillon model information for Monte Carlo reconstruction.

        Based on Cortex Gab2_C.cpp:getGab2CInfo

        Args:
            fixing: Fixing date (year fraction)
            expiry: Expiry date (year fraction)
            forward: Forward price

        Returns:
            Tuple of (forward, adjust_factor, exp_term, pure_variance)
        """
        t_fix = self.dt0(fixing)
        t_exp = self.dt0(expiry)

        adjust = self.get_adjustment_factor(expiry)

        pure_var = gab2_variance(
            0.0, t_fix, t_exp,
            self.params.mean_rev, self.params.corr,
            self.params.vol_short, self.params.vol_long
        )

        exp_term = np.exp(-self.params.mean_rev * t_exp)

        return forward, adjust, exp_term, pure_var

    def factor_correlation_matrix(self) -> np.ndarray:
        """
        Get 2x2 correlation matrix between factors.

        Returns:
            Correlation matrix [[1, rho], [rho, 1]]
        """
        return np.array([
            [1.0, self.params.corr],
            [self.params.corr, 1.0]
        ])

    def n_factors(self) -> int:
        """Number of stochastic factors."""
        return 2

    def n_states(self) -> int:
        """Number of state variables."""
        return 2

    def factor_names(self, asset_id: str = "CM") -> List[str]:
        """Get names of factors."""
        return [f"{asset_id}_Long", f"{asset_id}_Short"]

    def get_instant_vol(
        self,
        factor_index: int,
        fixing_date: float,
        curve_date: float
    ) -> float:
        """
        Get instantaneous volatility for a factor.

        Based on Cortex Gab2_C.cpp:getInstantVol

        Args:
            factor_index: Factor index (0=long, 1=short)
            fixing_date: Fixing date
            curve_date: Curve date

        Returns:
            Instantaneous volatility
        """
        adj = self.get_adjustment_factor(curve_date)
        w = np.exp(-self.params.mean_rev * (curve_date - fixing_date))

        if factor_index == 0:  # Long factor
            return adj * self.params.vol_long * (1 - w)
        elif factor_index == 1:  # Short factor
            return adj * self.params.vol_short * w
        else:
            raise ValueError(f"Unknown factor index {factor_index}")

    def calc_factor_time_integral(
        self,
        factor_index: int,
        t_start: float,
        t_end: float,
        curve_date: float
    ) -> float:
        """
        Calculate time integral of factor volatility.

        Based on Cortex Gab2_C.cpp:calcFactorTimeIntegral

        Args:
            factor_index: Factor index (0=long, 1=short)
            t_start: Start time
            t_end: End time
            curve_date: Curve date

        Returns:
            Time integral of factor volatility
        """
        adj = self.get_adjustment_factor(curve_date)
        dt = t_end - t_start

        exp_integ = (np.exp(-self.params.mean_rev * (curve_date - t_start)) *
                     (np.exp(self.params.mean_rev * dt) - 1.0) / self.params.mean_rev)

        if factor_index == 0:  # Long factor
            return adj * self.params.vol_long * (dt - exp_integ)
        elif factor_index == 1:  # Short factor
            return adj * self.params.vol_short * exp_integ
        else:
            raise ValueError(f"Unknown factor index {factor_index}")


class ExactDiffusion:
    """
    Exact diffusion for Gabillon 2-factor Monte Carlo simulation.

    Based on Cortex Gab2_C.cpp:ExactDiffusion

    Pre-computes diffusion coefficients for efficient state evolution.
    """

    def __init__(
        self,
        model: Gab2CModel,
        dates: np.ndarray,
        convex_adjust: bool = False
    ):
        """
        Initialize exact diffusion.

        Args:
            model: Gabillon model
            dates: Array of simulation dates
            convex_adjust: Whether to apply convexity adjustment
        """
        self.model = model
        self.dates = dates
        self.convex_adjust = convex_adjust

        n_steps = len(dates) - 1

        # Pre-allocate coefficient arrays
        self.long_stdev = np.zeros(n_steps)
        self.short_stdev1 = np.zeros(n_steps)
        self.short_stdev2 = np.zeros(n_steps)

        if convex_adjust:
            self.long_drift = np.zeros(n_steps)
            self.short_drift = np.zeros(n_steps)

        params = model.params
        v_long = params.vol_long
        v_short = params.vol_short
        rho_inf = params.corr
        mean_rev = params.mean_rev

        cov = v_short * rho_inf - v_long
        var = v_long**2 + v_short**2 - 2 * v_long * v_short * rho_inf

        # Pre-compute coefficients for each time step
        for i in range(n_steps):
            t1 = model.dt0(dates[i])
            t2 = model.dt0(dates[i + 1])

            sqrt_dt = np.sqrt(t2 - t1)

            cache = (np.exp(mean_rev * t2) - np.exp(mean_rev * t1)) / mean_rev
            term1 = cov * cache / sqrt_dt
            term2 = var * (np.exp(2 * mean_rev * t2) - np.exp(2 * mean_rev * t1)) / (2 * mean_rev)

            self.long_stdev[i] = v_long * sqrt_dt

            inner = term2 - term1**2
            if inner <= 0:
                raise ValueError("Numerical error in diffusion coefficient calculation")

            self.short_stdev1[i] = np.sqrt(inner / (1 - rho_inf**2))
            self.short_stdev2[i] = term1 - rho_inf * self.short_stdev1[i]

            if convex_adjust:
                self.long_drift[i] = v_long * (t2 - t1)
                self.short_drift[i] = v_short * cache

    def initialize_states(self, n_sims: int) -> np.ndarray:
        """
        Initialize state variables to zero.

        Args:
            n_sims: Number of simulations

        Returns:
            Initial states array (n_sims, 2)
        """
        return np.zeros((n_sims, 2))

    def generate_states(
        self,
        random_numbers: np.ndarray,
        previous_states: np.ndarray,
        time_index: int,
        convexity_adjustment: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Generate next state from previous state.

        Based on Cortex Gab2_C.cpp:GenerateStates

        Args:
            random_numbers: Random numbers (n_sims, 2) - independent standard normals
            previous_states: Previous states (n_sims, 2)
            time_index: Time step index
            convexity_adjustment: Optional convexity adjustment (n_sims, 2)

        Returns:
            New states (n_sims, 2)
        """
        n_sims = previous_states.shape[0]
        states = np.zeros((n_sims, 2))

        l_stdev = self.long_stdev[time_index]
        s_stdev1 = self.short_stdev1[time_index]
        s_stdev2 = self.short_stdev2[time_index]

        rnd_l = random_numbers[:, 0]
        rnd_s = random_numbers[:, 1]

        if not self.convex_adjust:
            states[:, 0] = previous_states[:, 0] + rnd_l * l_stdev
            states[:, 1] = previous_states[:, 1] + s_stdev1 * rnd_s + s_stdev2 * rnd_l
        else:
            l_drift = self.long_drift[time_index]
            s_drift = self.short_drift[time_index]
            v2_short = s_drift * self.model.params.vol_short
            v2_long = s_drift * self.model.params.vol_long

            cx_l = convexity_adjustment[:, 0]
            cx_s = convexity_adjustment[:, 1]

            states[:, 0] = previous_states[:, 0] + rnd_l * l_stdev + cx_l * l_drift
            states[:, 1] = (previous_states[:, 1] +
                           s_stdev1 * rnd_s + s_stdev2 * rnd_l +
                           v2_short * cx_s - v2_long * cx_l)

        return states


class CMReconstruction:
    """
    Forward price reconstruction from state variables.

    Based on Cortex Gab2_C.cpp:CM_Reconstruction
    """

    def __init__(self, model: Gab2CModel, forward_curve: Callable[[float], float]):
        """
        Initialize reconstruction.

        Args:
            model: Gabillon model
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

        Based on Cortex Gab2_C.cpp:InnerForward

        Args:
            states: State variables (n_sims, 2) - [S_L, S_S]
            start_time: Fixing time
            end_time: Expiry time

        Returns:
            Forward prices (n_sims,)
        """
        fwd, adjust_T, exp_T, pure_var = self.model.get_gab2c_info(
            start_time, end_time, self.forward_curve(end_time)
        )

        adj_var = adjust_T**2 * pure_var

        # f(t,T) = F(0,T) * exp(-0.5*adj_var + adjust_T * (S_L + exp(-mr*T) * S_S))
        s_l = states[:, 0]
        s_s = states[:, 1]

        return fwd * np.exp(-0.5 * adj_var + adjust_T * (s_l + exp_T * s_s))

    def spot(self, states: np.ndarray, time: float) -> np.ndarray:
        """
        Reconstruct spot prices (same as forward with start=end).

        Args:
            states: State variables (n_sims, 2)
            time: Observation time

        Returns:
            Spot prices (n_sims,)
        """
        return self.forward(states, time, time)
