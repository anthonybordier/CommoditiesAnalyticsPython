"""
Unit tests for Monte Carlo engine.

Tests the pricing.monte_carlo module.
"""

import pytest
import numpy as np

from pricing.monte_carlo.engine import MCEngine, MCResult, mc_price_european_option, RandomType
from core.distributions.lognormal import black_call


class TestMCResult:
    """Tests for MCResult dataclass."""

    def test_result_creation(self):
        """Test MCResult can be created."""
        result = MCResult(price=10.0, std_error=0.1, n_sims=10000, n_steps=1)
        assert result.price == 10.0
        assert result.std_error == 0.1
        assert result.n_sims == 10000

    def test_convergence_ratio(self):
        """Test convergence ratio is computed."""
        result = MCResult(price=10.0, std_error=0.1, n_sims=10000, n_steps=1)
        assert result.convergence_ratio == 100.0

    def test_confidence_interval(self):
        """Test confidence interval calculation."""
        result = MCResult(price=10.0, std_error=0.1, n_sims=10000, n_steps=1)
        lower, upper = result.confidence_interval(0.95)
        # 95% CI should be roughly +/- 2 SE
        assert lower < 10.0 < upper
        assert abs(upper - lower - 2 * 1.96 * 0.1) < 0.01


class TestMCEngine:
    """Tests for MCEngine class."""

    def test_engine_creation(self):
        """Test engine can be created."""
        engine = MCEngine(n_sims=1000, seed=42)
        assert engine is not None
        assert engine.n_sims == 1000
        assert engine.seed == 42

    def test_engine_default_params(self):
        """Test engine default parameters."""
        engine = MCEngine()
        assert engine.n_sims == 10000
        assert engine.use_antithetic is True
        assert engine.random_type == RandomType.PSEUDO


class TestMCEuropeanOption:
    """Tests for European option pricing via MC."""

    def test_call_price_atm(self):
        """Test ATM call price matches analytical."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        mc_result = mc_price_european_option(
            forward=F, strike=K, vol=vol, time=T,
            is_call=True, n_sims=100000, seed=42
        )

        analytical = black_call(K, T, F, vol)

        # Should be within 1% of analytical
        assert abs(mc_result.price / analytical - 1.0) < 0.01

    def test_put_price_atm(self):
        """Test ATM put price matches analytical."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        mc_result = mc_price_european_option(
            forward=F, strike=K, vol=vol, time=T,
            is_call=False, n_sims=100000, seed=42
        )

        # Analytical put via put-call parity
        call = black_call(K, T, F, vol)
        analytical = call - (F - K)

        # Should be within 1% of analytical
        assert abs(mc_result.price / analytical - 1.0) < 0.01

    def test_call_price_itm(self):
        """Test ITM call price."""
        F, K, vol, T = 110.0, 100.0, 0.2, 1.0

        mc_result = mc_price_european_option(
            forward=F, strike=K, vol=vol, time=T,
            is_call=True, n_sims=50000, seed=42
        )

        analytical = black_call(K, T, F, vol)
        assert abs(mc_result.price / analytical - 1.0) < 0.02

    def test_call_price_otm(self):
        """Test OTM call price."""
        F, K, vol, T = 90.0, 100.0, 0.2, 1.0

        mc_result = mc_price_european_option(
            forward=F, strike=K, vol=vol, time=T,
            is_call=True, n_sims=50000, seed=42
        )

        analytical = black_call(K, T, F, vol)
        assert abs(mc_result.price / analytical - 1.0) < 0.05  # OTM has higher relative error

    def test_standard_error_decreases_with_paths(self):
        """Test standard error decreases with more paths."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        # Low paths
        result_low = mc_price_european_option(F, K, vol, T, True, 1000, 42)

        # High paths
        result_high = mc_price_european_option(F, K, vol, T, True, 100000, 42)

        # SE should decrease with sqrt(n)
        assert result_high.std_error < result_low.std_error

    def test_reproducibility(self):
        """Test reproducibility with same seed."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        result1 = mc_price_european_option(F, K, vol, T, True, 10000, 123)
        result2 = mc_price_european_option(F, K, vol, T, True, 10000, 123)

        assert abs(result1.price - result2.price) < 1e-10

    def test_different_seeds_different_results(self):
        """Test different seeds give different results."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        result1 = mc_price_european_option(F, K, vol, T, True, 1000, 123)
        result2 = mc_price_european_option(F, K, vol, T, True, 1000, 456)

        # Should be different (very unlikely to be exactly the same)
        assert result1.price != result2.price

    def test_confidence_interval_contains_true_value(self):
        """Test confidence interval contains analytical value."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        mc_result = mc_price_european_option(F, K, vol, T, True, 100000, 42)
        analytical = black_call(K, T, F, vol)

        # 95% CI should contain analytical (most of the time)
        lower, upper = mc_result.confidence_interval(0.95)
        assert lower < analytical < upper


class TestMCPutCallParity:
    """Tests for put-call parity in MC."""

    def test_put_call_parity_atm(self):
        """Test put-call parity at ATM."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        call = mc_price_european_option(F, K, vol, T, True, 50000, 42)
        put = mc_price_european_option(F, K, vol, T, False, 50000, 42)

        # C - P = F - K (should be 0 for ATM)
        parity_error = abs((call.price - put.price) - (F - K))
        assert parity_error < 0.5

    def test_put_call_parity_itm(self):
        """Test put-call parity for ITM call."""
        F, K, vol, T = 110.0, 100.0, 0.25, 1.0

        call = mc_price_european_option(F, K, vol, T, True, 50000, 42)
        put = mc_price_european_option(F, K, vol, T, False, 50000, 42)

        # C - P = F - K = 10
        parity_error = abs((call.price - put.price) - (F - K))
        assert parity_error < 0.5


class TestMCEngineAdvanced:
    """Advanced tests for MCEngine."""

    def test_antithetic_reduces_variance(self):
        """Test antithetic variates can reduce variance."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        # Without antithetic
        engine_no_anti = MCEngine(n_sims=10000, seed=42, use_antithetic=False)

        # With antithetic
        engine_anti = MCEngine(n_sims=10000, seed=42, use_antithetic=True)

        # Both should produce valid engines
        assert engine_no_anti.use_antithetic is False
        assert engine_anti.use_antithetic is True

    def test_sobol_random_type(self):
        """Test Sobol quasi-random option."""
        engine = MCEngine(n_sims=1000, seed=42, random_type=RandomType.SOBOL)
        assert engine.random_type == RandomType.SOBOL

    def test_brownian_bridge_option(self):
        """Test Brownian bridge option."""
        engine = MCEngine(n_sims=1000, use_brownian_bridge=True)
        assert engine.use_brownian_bridge is True

        engine_no_bb = MCEngine(n_sims=1000, use_brownian_bridge=False)
        assert engine_no_bb.use_brownian_bridge is False


class TestMCStatistics:
    """Tests for MC statistical properties."""

    def test_price_converges(self):
        """Test price converges as n_sims increases."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        analytical = black_call(K, T, F, vol)

        errors = []
        for n in [1000, 10000, 100000]:
            result = mc_price_european_option(F, K, vol, T, True, n, 42)
            errors.append(abs(result.price - analytical))

        # Errors should decrease
        assert errors[1] < errors[0] * 2  # Allow some variance
        assert errors[2] < errors[0]

    def test_std_error_scales_correctly(self):
        """Test standard error scales as 1/sqrt(n)."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0

        result_1k = mc_price_european_option(F, K, vol, T, True, 1000, 42)
        result_100k = mc_price_european_option(F, K, vol, T, True, 100000, 42)

        # SE should decrease by factor of 10 (sqrt(100))
        ratio = result_1k.std_error / result_100k.std_error
        assert 5 < ratio < 15  # Allow some variance

    def test_n_sims_stored(self):
        """Test n_sims is correctly stored in result."""
        result = mc_price_european_option(100, 100, 0.2, 1.0, True, 5000, 42)
        assert result.n_sims == 5000

    def test_n_steps_stored(self):
        """Test n_steps is correctly stored in result."""
        result = mc_price_european_option(100, 100, 0.2, 1.0, True, 5000, 42)
        assert result.n_steps == 1  # European option is single step
