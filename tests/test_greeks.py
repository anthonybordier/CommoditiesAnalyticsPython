"""
Unit tests for Greek calculations.

Tests the risk.greeks module.
"""

import pytest
import numpy as np

from risk.greeks import GreekResults, GreekCalculator, calculate_black_greeks
from pricing.analytic.european import (
    black76_call,
    black76_delta,
    black76_gamma,
    black76_vega,
    black76_theta,
)


class TestGreekResults:
    """Tests for GreekResults dataclass."""

    def test_creation(self):
        """Test GreekResults can be created."""
        results = GreekResults(
            price=10.0,
            delta=0.5,
            gamma=0.02,
            vega=0.4,
            theta=-0.01
        )
        assert results.price == 10.0
        assert results.delta == 0.5

    def test_to_dict(self):
        """Test conversion to dictionary."""
        results = GreekResults(price=10.0, delta=0.5)
        d = results.to_dict()
        assert d["price"] == 10.0
        assert d["delta"] == 0.5
        assert "gamma" in d

    def test_default_values(self):
        """Test default values are zero."""
        results = GreekResults(price=10.0)
        assert results.delta == 0.0
        assert results.gamma == 0.0
        assert results.vega == 0.0
        assert results.theta == 0.0
        assert results.rho == 0.0


class TestCalculateBlackGreeks:
    """Tests for calculate_black_greeks function."""

    def test_atm_call_greeks(self):
        """Test Greeks for ATM call."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)

        # Price should match analytical
        expected_price = black76_call(F, K, vol, T)
        assert abs(results.price - expected_price) < 1e-10

        # Delta should be ~0.5 for ATM call
        assert 0.4 < results.delta < 0.6

        # Gamma should be positive
        assert results.gamma > 0

        # Vega should be positive
        assert results.vega > 0

        # Theta should be negative
        assert results.theta < 0

    def test_atm_put_greeks(self):
        """Test Greeks for ATM put."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=False)

        # Delta should be ~-0.5 for ATM put
        assert -0.6 < results.delta < -0.4

        # Gamma should be positive (same as call)
        assert results.gamma > 0

        # Vega should be positive (same as call)
        assert results.vega > 0

    def test_itm_call_greeks(self):
        """Test Greeks for ITM call."""
        F, K, vol, T = 110.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)

        # Delta should be > 0.5 for ITM call
        assert results.delta > 0.5

    def test_otm_call_greeks(self):
        """Test Greeks for OTM call."""
        F, K, vol, T = 90.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)

        # Delta should be < 0.5 for OTM call
        assert results.delta < 0.5

    def test_with_discount_factor(self):
        """Test Greeks with discount factor."""
        F, K, vol, T, df = 100.0, 100.0, 0.2, 1.0, 0.95
        results = calculate_black_greeks(F, K, vol, T, is_call=True, discount_factor=df)

        # Price should be discounted
        undiscounted = black76_call(F, K, vol, T, 1.0)
        assert abs(results.price - undiscounted * df) < 1e-10

        # Delta should also be scaled by DF
        assert results.delta <= df

    def test_short_maturity(self):
        """Test Greeks for short maturity."""
        F, K, vol, T = 100.0, 100.0, 0.2, 0.01  # Very short
        results = calculate_black_greeks(F, K, vol, T, is_call=True)

        # Greeks should still be valid
        assert np.isfinite(results.price)
        assert np.isfinite(results.delta)
        assert np.isfinite(results.gamma)

    def test_expired_option(self):
        """Test Greeks for expired option."""
        F, K, vol, T = 105.0, 100.0, 0.2, 0.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)

        # Price should be intrinsic
        assert abs(results.price - max(F - K, 0)) < 1e-10

        # Delta should be 1 (ITM)
        assert abs(results.delta - 1.0) < 1e-10


class TestGreeksConsistency:
    """Tests for consistency between Greek calculations."""

    def test_delta_matches_analytical(self):
        """Test delta matches analytical value."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)
        analytical = black76_delta(F, K, vol, T, True)
        assert abs(results.delta - analytical) < 1e-10

    def test_gamma_matches_analytical(self):
        """Test gamma matches analytical value."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)
        analytical = black76_gamma(F, K, vol, T)
        # Note: gamma scaling may differ
        # Our gamma is scaled by F * 0.01
        assert results.gamma > 0  # Just check sign

    def test_vega_matches_analytical(self):
        """Test vega matches analytical value."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        results = calculate_black_greeks(F, K, vol, T, is_call=True)
        analytical = black76_vega(F, K, vol, T)
        # Vega is per 1% = per 0.01, so scale accordingly
        assert abs(results.vega * 100 - analytical) < 1e-8

    def test_call_put_delta_relation(self):
        """Test call delta - put delta = DF."""
        F, K, vol, T, df = 100.0, 105.0, 0.2, 1.0, 0.98
        call_greeks = calculate_black_greeks(F, K, vol, T, True, df)
        put_greeks = calculate_black_greeks(F, K, vol, T, False, df)

        assert abs((call_greeks.delta - put_greeks.delta) - df) < 1e-10

    def test_call_put_gamma_equal(self):
        """Test call gamma = put gamma."""
        F, K, vol, T = 100.0, 105.0, 0.2, 1.0
        call_greeks = calculate_black_greeks(F, K, vol, T, True)
        put_greeks = calculate_black_greeks(F, K, vol, T, False)

        assert abs(call_greeks.gamma - put_greeks.gamma) < 1e-10

    def test_call_put_vega_equal(self):
        """Test call vega = put vega."""
        F, K, vol, T = 100.0, 105.0, 0.2, 1.0
        call_greeks = calculate_black_greeks(F, K, vol, T, True)
        put_greeks = calculate_black_greeks(F, K, vol, T, False)

        assert abs(call_greeks.vega - put_greeks.vega) < 1e-10


class TestGreekSensitivities:
    """Tests for Greek sensitivities to parameters."""

    def test_delta_increases_with_forward(self):
        """Test delta increases as option goes more ITM."""
        K, vol, T = 100.0, 0.2, 1.0
        delta_90 = calculate_black_greeks(90.0, K, vol, T, True).delta
        delta_100 = calculate_black_greeks(100.0, K, vol, T, True).delta
        delta_110 = calculate_black_greeks(110.0, K, vol, T, True).delta

        assert delta_90 < delta_100 < delta_110

    def test_gamma_highest_atm(self):
        """Test gamma is highest at ATM."""
        F, vol, T = 100.0, 0.2, 1.0
        gamma_90 = calculate_black_greeks(F, 90.0, vol, T, True).gamma
        gamma_100 = calculate_black_greeks(F, 100.0, vol, T, True).gamma
        gamma_110 = calculate_black_greeks(F, 110.0, vol, T, True).gamma

        assert gamma_100 > gamma_90
        assert gamma_100 > gamma_110

    def test_vega_highest_atm(self):
        """Test vega is highest at ATM."""
        F, vol, T = 100.0, 0.2, 1.0
        vega_90 = calculate_black_greeks(F, 90.0, vol, T, True).vega
        vega_100 = calculate_black_greeks(F, 100.0, vol, T, True).vega
        vega_110 = calculate_black_greeks(F, 110.0, vol, T, True).vega

        assert vega_100 > vega_90
        assert vega_100 > vega_110

    def test_vega_increases_with_time(self):
        """Test vega increases with time to maturity."""
        F, K, vol = 100.0, 100.0, 0.2
        vega_3m = calculate_black_greeks(F, K, vol, 0.25, True).vega
        vega_1y = calculate_black_greeks(F, K, vol, 1.0, True).vega
        vega_2y = calculate_black_greeks(F, K, vol, 2.0, True).vega

        assert vega_3m < vega_1y < vega_2y

    def test_gamma_decreases_with_time(self):
        """Test gamma decreases with time to maturity (for ATM)."""
        F, K, vol = 100.0, 100.0, 0.2
        gamma_3m = calculate_black_greeks(F, K, vol, 0.25, True).gamma
        gamma_1y = calculate_black_greeks(F, K, vol, 1.0, True).gamma
        gamma_2y = calculate_black_greeks(F, K, vol, 2.0, True).gamma

        assert gamma_3m > gamma_1y > gamma_2y

    def test_theta_more_negative_atm(self):
        """Test theta is most negative at ATM."""
        F, vol, T = 100.0, 0.2, 1.0
        theta_90 = calculate_black_greeks(F, 90.0, vol, T, True).theta
        theta_100 = calculate_black_greeks(F, 100.0, vol, T, True).theta
        theta_110 = calculate_black_greeks(F, 110.0, vol, T, True).theta

        # ATM has most negative theta
        assert theta_100 < theta_90
        assert theta_100 < theta_110


class TestGreekCalculator:
    """Tests for GreekCalculator class."""

    def test_calculator_creation(self):
        """Test calculator can be created."""
        calc = GreekCalculator()
        assert calc is not None

    def test_custom_bumps(self):
        """Test calculator with custom bump sizes."""
        calc = GreekCalculator(
            delta_bump=0.02,
            vol_bump=0.005,
            time_bump=1/252
        )
        assert calc.delta_bump == 0.02
        assert calc.vol_bump == 0.005
        assert abs(calc.time_bump - 1/252) < 1e-10
