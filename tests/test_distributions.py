"""
Unit tests for core distributions.

Tests Lognormal, Normal, SABR, Heston, and SVI pricing laws.
"""

import pytest
import numpy as np
from scipy.stats import norm

from core.distributions.base import OptionType
from core.distributions.lognormal import LognormalLaw, lognormal, black_call, black_put
from core.distributions.normal import NormalLaw, normal
from core.distributions.sabr import SABRLaw, sabr
from core.distributions.heston import HestonLaw, heston
from core.distributions.svi import SVILaw, svi


class TestLognormalLaw:
    """Tests for LognormalLaw (Black-Scholes)."""

    def test_call_price_atm(self):
        """Test ATM call price."""
        law = lognormal()
        F, K, T, sigma = 100.0, 100.0, 1.0, 0.2
        price = law.callprice(K, T, F, sigma)
        # ATM call price ~ 0.4 * F * sigma * sqrt(T)
        expected_approx = 0.4 * F * sigma * np.sqrt(T)
        assert abs(price - expected_approx) < 1.0  # Within $1

    def test_call_price_itm(self):
        """Test ITM call price."""
        law = lognormal()
        F, K, T, sigma = 110.0, 100.0, 1.0, 0.2
        price = law.callprice(K, T, F, sigma)
        intrinsic = F - K
        assert price > intrinsic  # Should be above intrinsic

    def test_call_price_otm(self):
        """Test OTM call price."""
        law = lognormal()
        F, K, T, sigma = 90.0, 100.0, 1.0, 0.2
        price = law.callprice(K, T, F, sigma)
        assert price > 0  # Should have time value
        assert price < F  # Should be less than forward

    def test_put_call_parity(self):
        """Test put-call parity: C - P = F - K."""
        law = lognormal()
        F, K, T, sigma = 100.0, 105.0, 1.0, 0.25
        call = law.price(OptionType.CALL, K, T, F, sigma)
        put = law.price(OptionType.PUT, K, T, F, sigma)
        assert abs((call - put) - (F - K)) < 1e-10

    def test_zero_vol(self):
        """Test with zero volatility."""
        law = lognormal()
        F, K, T, sigma = 100.0, 95.0, 1.0, 0.0
        price = law.callprice(K, T, F, sigma)
        assert abs(price - max(F - K, 0)) < 1e-10

    def test_implied_vol_roundtrip(self):
        """Test implied vol calculation roundtrips."""
        law = lognormal()
        F, K, T, sigma = 100.0, 100.0, 1.0, 0.25
        price = law.callprice(K, T, F, sigma)
        impl_vol = law.impliedvol(OptionType.CALL, K, T, F, price)
        assert abs(impl_vol - sigma) < 1e-8

    def test_cdf_at_forward(self):
        """Test CDF at forward is approximately 0.5."""
        law = lognormal()
        F, T, sigma = 100.0, 1.0, 0.2
        cdf_at_f = law.cdf(F, T, F, sigma)
        # For lognormal, CDF at forward is slightly below 0.5 due to skew
        assert 0.4 < cdf_at_f < 0.6

    def test_delta_bounds(self):
        """Test delta is in [0, 1] for calls."""
        law = lognormal()
        F, T, sigma = 100.0, 1.0, 0.2
        for K in [80, 100, 120]:
            delta = law.delta(OptionType.CALL, K, T, F, sigma)
            assert 0 <= delta <= 1

    def test_binary_call_at_forward(self):
        """Test binary call at forward is approximately 0.5."""
        law = lognormal()
        F, K, T, sigma = 100.0, 100.0, 1.0, 0.2
        binary = law.binarycallprice(K, T, F, sigma)
        assert 0.4 < binary < 0.6


class TestNormalLaw:
    """Tests for NormalLaw (Bachelier)."""

    def test_call_price_atm(self):
        """Test ATM normal call price."""
        law = normal()
        F, K, T, sigma = 100.0, 100.0, 1.0, 20.0  # Normal vol in absolute terms
        price = law.callprice(K, T, F, sigma)
        # ATM normal call ~ 0.4 * sigma * sqrt(T)
        expected_approx = 0.4 * sigma * np.sqrt(T)
        assert abs(price - expected_approx) < 1.0

    def test_put_call_parity(self):
        """Test put-call parity for normal model."""
        law = normal()
        F, K, T, sigma = 0.05, 0.06, 1.0, 0.01
        call = law.price(OptionType.CALL, K, T, F, sigma)
        put = law.price(OptionType.PUT, K, T, F, sigma)
        assert abs((call - put) - (F - K)) < 1e-10

    def test_symmetric_smile(self):
        """Test normal model has symmetric smile."""
        law = normal()
        F, T, sigma = 100.0, 1.0, 20.0
        K_low, K_high = 90.0, 110.0
        call_low = law.callprice(K_low, T, F, sigma)
        call_high = law.callprice(K_high, T, F, sigma)
        put_low = law.price(OptionType.PUT, K_low, T, F, sigma)
        put_high = law.price(OptionType.PUT, K_high, T, F, sigma)
        # Time values should be symmetric around ATM
        tv_low = call_low - max(F - K_low, 0)
        tv_high = put_high - max(K_high - F, 0)
        assert abs(tv_low - tv_high) < 0.1

    def test_cdf_symmetry(self):
        """Test CDF symmetry around forward."""
        law = normal()
        F, T, sigma = 100.0, 1.0, 20.0
        cdf_low = law.cdf(F - sigma, T, F, sigma)
        cdf_high = law.cdf(F + sigma, T, F, sigma)
        # For symmetric distribution: CDF(F-sigma) = 1 - CDF(F+sigma)
        assert abs(cdf_low - (1 - cdf_high)) < 0.01


class TestSABRLaw:
    """Tests for SABRLaw."""

    def test_atm_vol_matches_sigma(self):
        """Test ATM vol is close to input sigma for beta=1."""
        law = SABRLaw(alpha=0.5, beta=1.0, rho=-0.2)
        F, T, sigma = 100.0, 1.0, 0.2
        atm_vol = law.lognormalvol(F, T, F, sigma)
        # Should be close to sigma with small correction
        assert abs(atm_vol / sigma - 1.0) < 0.1

    def test_smile_with_negative_rho(self):
        """Test negative rho produces typical equity skew."""
        law = SABRLaw(alpha=0.5, beta=1.0, rho=-0.3)
        F, T, sigma = 100.0, 1.0, 0.2
        vol_90 = law.lognormalvol(90, T, F, sigma)
        vol_100 = law.lognormalvol(100, T, F, sigma)
        vol_110 = law.lognormalvol(110, T, F, sigma)
        # Negative rho: low strike vol > ATM > high strike vol
        assert vol_90 > vol_100 > vol_110

    def test_smile_with_positive_rho(self):
        """Test positive rho produces commodity-like smile."""
        law = SABRLaw(alpha=0.5, beta=1.0, rho=0.3)
        F, T, sigma = 100.0, 1.0, 0.2
        vol_90 = law.lognormalvol(90, T, F, sigma)
        vol_100 = law.lognormalvol(100, T, F, sigma)
        vol_110 = law.lognormalvol(110, T, F, sigma)
        # Positive rho: high strike vol > ATM > low strike vol
        assert vol_110 > vol_100 > vol_90

    def test_symmetric_smile_rho_zero(self):
        """Test rho=0 produces symmetric smile."""
        law = SABRLaw(alpha=0.5, beta=1.0, rho=0.0)
        F, T, sigma = 100.0, 1.0, 0.2
        vol_90 = law.lognormalvol(90, T, F, sigma)
        vol_110 = law.lognormalvol(110, T, F, sigma)
        # Should be approximately equal
        assert abs(vol_90 - vol_110) < 0.01

    def test_beta_zero(self):
        """Test SABR with beta=0 (normal backbone)."""
        law = SABRLaw(alpha=0.3, beta=0.0, rho=0.0)
        F, T, sigma = 0.05, 1.0, 0.01
        atm_vol = law.lognormalvol(F, T, F, sigma)
        # Should convert to lognormal vol
        assert atm_vol > 0

    def test_call_price_positive(self):
        """Test call prices are positive."""
        law = SABRLaw(alpha=0.5, beta=1.0, rho=-0.2)
        F, T, sigma = 100.0, 1.0, 0.2
        for K in [80, 100, 120]:
            price = law.callprice(K, T, F, sigma)
            assert price > 0

    def test_put_call_parity(self):
        """Test put-call parity holds for SABR."""
        law = SABRLaw(alpha=0.5, beta=1.0, rho=-0.2)
        F, K, T, sigma = 100.0, 105.0, 1.0, 0.2
        call = law.callprice(K, T, F, sigma)
        put = law.price(OptionType.PUT, K, T, F, sigma)
        assert abs((call - put) - (F - K)) < 0.01


class TestHestonLaw:
    """Tests for HestonLaw."""

    def test_law_creation(self):
        """Test Heston law can be created."""
        law = HestonLaw(lambda_=2.0, alpha=0.5, rho=-0.7)
        assert law is not None

    def test_call_price_positive(self):
        """Test Heston call prices are positive."""
        # lambda_ = mean reversion, alpha = vol of vol / ATM vol, rho = correlation
        law = HestonLaw(lambda_=2.0, alpha=0.5, rho=-0.7)
        F, T, sigma = 100.0, 1.0, 0.2  # sigma is the ATM vol
        for K in [80, 100, 120]:
            price = law.callprice(K, T, F, sigma)
            assert price > 0

    def test_convergence_to_black_scholes(self):
        """Test Heston converges to BS when vol-of-vol is small."""
        # With alpha (vol-of-vol) very small, Heston should match BS
        sigma = 0.2  # ATM vol
        law = HestonLaw(lambda_=5.0, alpha=0.01, rho=0.0)  # Very small alpha
        F, K, T = 100.0, 100.0, 1.0
        heston_price = law.callprice(K, T, F, sigma)
        bs_price = black_call(K, T, F, sigma)
        # Should be close (within 5%)
        assert abs(heston_price / bs_price - 1.0) < 0.05

    def test_put_call_parity(self):
        """Test put-call parity for Heston."""
        law = HestonLaw(lambda_=2.0, alpha=0.5, rho=-0.7)
        F, K, T, sigma = 100.0, 105.0, 1.0, 0.2
        call = law.callprice(K, T, F, sigma)
        put = law.price(OptionType.PUT, K, T, F, sigma)
        assert abs((call - put) - (F - K)) < 0.5

    def test_lewis_vs_complex_integration(self):
        """Test Lewis and complex integration methods give similar results."""
        law_lewis = HestonLaw(lambda_=2.0, alpha=0.5, rho=-0.5, integ_method="lewis")
        law_complex = HestonLaw(lambda_=2.0, alpha=0.5, rho=-0.5, integ_method="complex")
        F, K, T, sigma = 100.0, 100.0, 1.0, 0.2
        price_lewis = law_lewis.callprice(K, T, F, sigma)
        price_complex = law_complex.callprice(K, T, F, sigma)
        # Should be very close
        assert abs(price_lewis - price_complex) < 0.1


class TestSVILaw:
    """Tests for SVI (Stochastic Volatility Inspired) Law."""

    def test_law_creation(self):
        """Test SVI law can be created."""
        law = SVILaw(b=0.2, m=0.0, rho=-0.3, sigmasvi=0.2)
        assert law is not None

    def test_vol_positive(self):
        """Test SVI implied vols are positive."""
        law = SVILaw(b=0.2, m=0.0, rho=-0.2, sigmasvi=0.2)
        F, T = 100.0, 1.0
        a = 0.04  # Level parameter
        for K in [80, 100, 120]:
            vol = law.vol(K, T, F, a)
            assert vol > 0

    def test_smile_shape(self):
        """Test SVI produces valid smile shape."""
        law = SVILaw(b=0.2, m=0.0, rho=-0.3, sigmasvi=0.2)
        F, T = 100.0, 1.0
        a = 0.04  # Level parameter
        # SVI should produce a smile shape
        vol_atm = law.vol(F, T, F, a)
        vol_low = law.vol(80, T, F, a)
        vol_high = law.vol(120, T, F, a)
        # With negative rho, low strike should have higher vol
        assert vol_low > vol_atm or vol_high > vol_atm  # U-shape or skew

    def test_call_price_positive(self):
        """Test SVI call prices are positive."""
        law = SVILaw(b=0.2, m=0.0, rho=-0.2, sigmasvi=0.2)
        F, T = 100.0, 1.0
        a = 0.04
        for K in [80, 100, 120]:
            price = law.callprice(K, T, F, a)
            assert price > 0

    def test_put_call_parity(self):
        """Test put-call parity for SVI."""
        law = SVILaw(b=0.2, m=0.0, rho=-0.2, sigmasvi=0.2)
        F, K, T = 100.0, 105.0, 1.0
        a = 0.04
        call = law.callprice(K, T, F, a)
        put = law.price(OptionType.PUT, K, T, F, a)
        # Put-call parity: C - P = F - K
        assert abs((call - put) - (F - K)) < 0.01


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_black_call(self):
        """Test black_call convenience function."""
        price = black_call(100.0, 1.0, 100.0, 0.2)
        expected = lognormal().callprice(100.0, 1.0, 100.0, 0.2)
        assert abs(price - expected) < 1e-10

    def test_black_put(self):
        """Test black_put convenience function."""
        price = black_put(100.0, 1.0, 100.0, 0.2)
        expected = lognormal().price(OptionType.PUT, 100.0, 1.0, 100.0, 0.2)
        assert abs(price - expected) < 1e-10

    def test_sabr_factory(self):
        """Test sabr factory function."""
        law = sabr(alpha=0.5, beta=0.8, rho=-0.2)
        assert law.alpha == 0.5
        assert law.beta == 0.8
        assert law.rho == -0.2

    def test_heston_factory(self):
        """Test heston factory function."""
        law = heston(lambda_=2.0, alpha=0.5, rho=-0.7)
        assert law.lambda_ == 2.0
        assert law.alpha == 0.5
        assert law.rho == -0.7

    def test_svi_factory(self):
        """Test svi factory function."""
        law = svi(b=0.2, m=0.0, rho=-0.3, sigmasvi=0.2)
        assert law.b == 0.2
        assert law.m == 0.0
        assert law.rho == -0.3
        assert law.sigmasvi == 0.2
