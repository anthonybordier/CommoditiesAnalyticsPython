"""
Unit tests for European option pricing (Black-76).

Tests the pricing.analytic.european module.
"""

import pytest
import numpy as np
from scipy.stats import norm

from pricing.analytic.european import (
    EuropeanOption,
    EuropeanPricer,
    OptionType,
    black76_call,
    black76_put,
    black76_price,
    black76_delta,
    black76_gamma,
    black76_vega,
    black76_theta,
    black76_implied_vol,
)


class TestBlack76Call:
    """Tests for Black-76 call pricing."""

    def test_atm_call(self):
        """Test ATM call price."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        price = black76_call(F, K, vol, T)
        # ATM call ~ 0.4 * F * vol * sqrt(T)
        expected_approx = 0.4 * F * vol * np.sqrt(T)
        assert abs(price - expected_approx) < 1.0

    def test_itm_call(self):
        """Test ITM call price."""
        F, K, vol, T = 110.0, 100.0, 0.2, 1.0
        price = black76_call(F, K, vol, T)
        intrinsic = F - K
        assert price > intrinsic

    def test_otm_call(self):
        """Test OTM call price."""
        F, K, vol, T = 90.0, 100.0, 0.2, 1.0
        price = black76_call(F, K, vol, T)
        assert 0 < price < F

    def test_zero_vol(self):
        """Test with zero volatility."""
        F, K, vol, T = 105.0, 100.0, 0.0, 1.0
        price = black76_call(F, K, vol, T)
        assert abs(price - max(F - K, 0)) < 1e-10

    def test_expired(self):
        """Test at expiry."""
        F, K, vol, T = 105.0, 100.0, 0.2, 0.0
        price = black76_call(F, K, vol, T)
        assert abs(price - max(F - K, 0)) < 1e-10

    def test_with_discount(self):
        """Test with discount factor."""
        F, K, vol, T, df = 100.0, 100.0, 0.2, 1.0, 0.95
        price = black76_call(F, K, vol, T, df)
        price_no_df = black76_call(F, K, vol, T, 1.0)
        assert abs(price - price_no_df * df) < 1e-10


class TestBlack76Put:
    """Tests for Black-76 put pricing."""

    def test_atm_put(self):
        """Test ATM put price."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        price = black76_put(F, K, vol, T)
        # ATM put = ATM call (forward = strike)
        call = black76_call(F, K, vol, T)
        assert abs(price - call) < 1e-10

    def test_itm_put(self):
        """Test ITM put price."""
        F, K, vol, T = 90.0, 100.0, 0.2, 1.0
        price = black76_put(F, K, vol, T)
        intrinsic = K - F
        assert price > intrinsic

    def test_otm_put(self):
        """Test OTM put price."""
        F, K, vol, T = 110.0, 100.0, 0.2, 1.0
        price = black76_put(F, K, vol, T)
        assert 0 < price < K


class TestPutCallParity:
    """Tests for put-call parity."""

    def test_put_call_parity_atm(self):
        """Test put-call parity at ATM."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        call = black76_call(F, K, vol, T)
        put = black76_put(F, K, vol, T)
        assert abs((call - put) - (F - K)) < 1e-10

    def test_put_call_parity_itm(self):
        """Test put-call parity for ITM call."""
        F, K, vol, T = 110.0, 100.0, 0.25, 1.5
        call = black76_call(F, K, vol, T)
        put = black76_put(F, K, vol, T)
        assert abs((call - put) - (F - K)) < 1e-10

    def test_put_call_parity_otm(self):
        """Test put-call parity for OTM call."""
        F, K, vol, T = 90.0, 100.0, 0.25, 0.5
        call = black76_call(F, K, vol, T)
        put = black76_put(F, K, vol, T)
        assert abs((call - put) - (F - K)) < 1e-10

    def test_put_call_parity_with_discount(self):
        """Test put-call parity with discount factor."""
        F, K, vol, T, df = 105.0, 100.0, 0.2, 1.0, 0.95
        call = black76_call(F, K, vol, T, df)
        put = black76_put(F, K, vol, T, df)
        assert abs((call - put) - df * (F - K)) < 1e-10


class TestBlack76Greeks:
    """Tests for Black-76 Greeks."""

    def test_delta_call_bounds(self):
        """Test call delta is in [0, DF]."""
        F, K, vol, T, df = 100.0, 100.0, 0.2, 1.0, 0.98
        delta = black76_delta(F, K, vol, T, True, df)
        assert 0 <= delta <= df

    def test_delta_put_bounds(self):
        """Test put delta is in [-DF, 0]."""
        F, K, vol, T, df = 100.0, 100.0, 0.2, 1.0, 0.98
        delta = black76_delta(F, K, vol, T, False, df)
        assert -df <= delta <= 0

    def test_delta_atm(self):
        """Test ATM delta is approximately 0.5 * DF."""
        F, K, vol, T, df = 100.0, 100.0, 0.2, 1.0, 1.0
        delta = black76_delta(F, K, vol, T, True, df)
        assert abs(delta - 0.5) < 0.1

    def test_delta_call_put_relation(self):
        """Test delta_call - delta_put = DF."""
        F, K, vol, T, df = 100.0, 105.0, 0.2, 1.0, 0.95
        delta_call = black76_delta(F, K, vol, T, True, df)
        delta_put = black76_delta(F, K, vol, T, False, df)
        assert abs((delta_call - delta_put) - df) < 1e-10

    def test_gamma_positive(self):
        """Test gamma is always positive."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        gamma = black76_gamma(F, K, vol, T)
        assert gamma > 0

    def test_gamma_atm_maximum(self):
        """Test gamma is maximum at ATM."""
        F, vol, T = 100.0, 0.2, 1.0
        gamma_atm = black76_gamma(F, F, vol, T)
        gamma_itm = black76_gamma(F, 90, vol, T)
        gamma_otm = black76_gamma(F, 110, vol, T)
        assert gamma_atm > gamma_itm
        assert gamma_atm > gamma_otm

    def test_vega_positive(self):
        """Test vega is always positive."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        vega = black76_vega(F, K, vol, T)
        assert vega > 0

    def test_vega_atm_maximum(self):
        """Test vega is maximum at ATM."""
        F, vol, T = 100.0, 0.2, 1.0
        vega_atm = black76_vega(F, F, vol, T)
        vega_itm = black76_vega(F, 90, vol, T)
        vega_otm = black76_vega(F, 110, vol, T)
        assert vega_atm > vega_itm
        assert vega_atm > vega_otm

    def test_theta_negative(self):
        """Test theta is negative (time decay)."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        theta = black76_theta(F, K, vol, T, True)
        assert theta < 0

    def test_delta_numerical_check(self):
        """Test delta matches numerical derivative."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        delta = black76_delta(F, K, vol, T, True)
        # Numerical delta
        bump = 0.01
        price_up = black76_call(F + bump, K, vol, T)
        price_down = black76_call(F - bump, K, vol, T)
        num_delta = (price_up - price_down) / (2 * bump)
        assert abs(delta - num_delta) < 1e-6

    def test_gamma_numerical_check(self):
        """Test gamma matches numerical second derivative."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        gamma = black76_gamma(F, K, vol, T)
        # Numerical gamma
        bump = 0.01
        price_up = black76_call(F + bump, K, vol, T)
        price_down = black76_call(F - bump, K, vol, T)
        price_mid = black76_call(F, K, vol, T)
        num_gamma = (price_up + price_down - 2 * price_mid) / (bump ** 2)
        assert abs(gamma - num_gamma) < 1e-4

    def test_vega_numerical_check(self):
        """Test vega matches numerical derivative."""
        F, K, vol, T = 100.0, 100.0, 0.2, 1.0
        vega = black76_vega(F, K, vol, T)
        # Numerical vega
        bump = 0.0001
        price_up = black76_call(F, K, vol + bump, T)
        price_down = black76_call(F, K, vol - bump, T)
        num_vega = (price_up - price_down) / (2 * bump)
        assert abs(vega - num_vega) < 1e-4


class TestBlack76ImpliedVol:
    """Tests for implied volatility calculation."""

    def test_implied_vol_roundtrip(self):
        """Test implied vol roundtrips correctly."""
        F, K, vol, T = 100.0, 100.0, 0.25, 1.0
        price = black76_call(F, K, vol, T)
        impl_vol = black76_implied_vol(F, K, price, T, True)
        assert abs(impl_vol - vol) < 1e-8

    def test_implied_vol_itm(self):
        """Test implied vol for ITM option."""
        F, K, vol, T = 110.0, 100.0, 0.20, 1.0
        price = black76_call(F, K, vol, T)
        impl_vol = black76_implied_vol(F, K, price, T, True)
        assert abs(impl_vol - vol) < 1e-8

    def test_implied_vol_otm(self):
        """Test implied vol for OTM option."""
        F, K, vol, T = 90.0, 100.0, 0.30, 1.0
        price = black76_call(F, K, vol, T)
        impl_vol = black76_implied_vol(F, K, price, T, True)
        assert abs(impl_vol - vol) < 1e-8

    def test_implied_vol_put(self):
        """Test implied vol for put."""
        F, K, vol, T = 100.0, 105.0, 0.22, 0.5
        price = black76_put(F, K, vol, T)
        impl_vol = black76_implied_vol(F, K, price, T, False)
        assert abs(impl_vol - vol) < 1e-8

    def test_implied_vol_low_price(self):
        """Test implied vol for low price (OTM)."""
        F, K, vol, T = 100.0, 130.0, 0.15, 0.25
        price = black76_call(F, K, vol, T)
        impl_vol = black76_implied_vol(F, K, price, T, True)
        assert abs(impl_vol - vol) < 1e-6

    def test_implied_vol_below_intrinsic_raises(self):
        """Test implied vol raises for price below intrinsic."""
        F, K, T = 110.0, 100.0, 1.0
        intrinsic = F - K
        with pytest.raises(ValueError):
            black76_implied_vol(F, K, intrinsic - 1, T, True)


class TestEuropeanOption:
    """Tests for EuropeanOption class."""

    def test_option_creation(self):
        """Test option can be created."""
        opt = EuropeanOption(strike=100.0, expiry=1.0)
        assert opt.strike == 100.0
        assert opt.expiry == 1.0
        assert opt.option_type == OptionType.CALL
        assert opt.notional == 1.0

    def test_option_put(self):
        """Test put option creation."""
        opt = EuropeanOption(strike=100.0, expiry=1.0, option_type=OptionType.PUT)
        assert not opt.is_call

    def test_option_with_notional(self):
        """Test option with notional."""
        opt = EuropeanOption(strike=100.0, expiry=1.0, notional=1000.0)
        assert opt.notional == 1000.0


class TestEuropeanPricer:
    """Tests for EuropeanPricer class."""

    def test_pricer_creation(self):
        """Test pricer can be created."""
        pricer = EuropeanPricer()
        assert pricer is not None

    def test_price_with_explicit_inputs(self):
        """Test pricing with explicit inputs."""
        pricer = EuropeanPricer()
        opt = EuropeanOption(strike=100.0, expiry=1.0)
        price = pricer.price(opt, forward=100.0, vol=0.2, discount_factor=1.0)
        expected = black76_call(100.0, 100.0, 0.2, 1.0)
        assert abs(price - expected) < 1e-10

    def test_price_with_notional(self):
        """Test pricing with notional."""
        pricer = EuropeanPricer()
        opt = EuropeanOption(strike=100.0, expiry=1.0, notional=1000.0)
        price = pricer.price(opt, forward=100.0, vol=0.2, discount_factor=1.0)
        unit_price = black76_call(100.0, 100.0, 0.2, 1.0)
        assert abs(price - unit_price * 1000.0) < 1e-8

    def test_delta(self):
        """Test delta calculation."""
        pricer = EuropeanPricer()
        opt = EuropeanOption(strike=100.0, expiry=1.0)
        delta = pricer.delta(opt, forward=100.0, vol=0.2, discount_factor=1.0)
        expected = black76_delta(100.0, 100.0, 0.2, 1.0, True)
        assert abs(delta - expected) < 1e-10

    def test_gamma(self):
        """Test gamma calculation."""
        pricer = EuropeanPricer()
        opt = EuropeanOption(strike=100.0, expiry=1.0)
        gamma = pricer.gamma(opt, forward=100.0, vol=0.2, discount_factor=1.0)
        expected = black76_gamma(100.0, 100.0, 0.2, 1.0)
        assert abs(gamma - expected) < 1e-10

    def test_vega(self):
        """Test vega calculation."""
        pricer = EuropeanPricer()
        opt = EuropeanOption(strike=100.0, expiry=1.0)
        vega = pricer.vega(opt, forward=100.0, vol=0.2, discount_factor=1.0)
        expected = black76_vega(100.0, 100.0, 0.2, 1.0)
        assert abs(vega - expected) < 1e-10

    def test_implied_vol(self):
        """Test implied vol calculation."""
        pricer = EuropeanPricer()
        opt = EuropeanOption(strike=100.0, expiry=1.0)
        price = black76_call(100.0, 100.0, 0.25, 1.0)
        impl_vol = pricer.implied_vol(opt, price, forward=100.0, discount_factor=1.0)
        assert abs(impl_vol - 0.25) < 1e-8
