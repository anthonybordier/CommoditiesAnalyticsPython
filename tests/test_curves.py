"""
Unit tests for forward and volatility curves.

Tests the core.curves module.
"""

import pytest
import numpy as np

from core.curves.forward_curve import ForwardCurve, PriceInterpType
from core.curves.vol_curve import VolCurve, VolInterpType


class TestForwardCurve:
    """Tests for ForwardCurve class."""

    @pytest.fixture
    def simple_curve(self):
        """Create a simple forward curve."""
        pricing_date = 0.0
        pillars = np.array([0.25, 0.5, 1.0, 2.0])
        prices = np.array([100.0, 101.0, 103.0, 108.0])
        return ForwardCurve(pricing_date, pillars, prices)

    def test_curve_creation(self, simple_curve):
        """Test curve can be created."""
        assert simple_curve is not None

    def test_exact_pillar_interpolation(self, simple_curve):
        """Test interpolation at pillar points."""
        assert abs(simple_curve.price(0.25) - 100.0) < 1e-10
        assert abs(simple_curve.price(0.5) - 101.0) < 1e-10
        assert abs(simple_curve.price(1.0) - 103.0) < 1e-10
        assert abs(simple_curve.price(2.0) - 108.0) < 1e-10

    def test_linear_interpolation(self, simple_curve):
        """Test linear interpolation between pillars."""
        # Midpoint between 0.25 and 0.5 should give (100 + 101) / 2
        fwd = simple_curve.price(0.375)
        assert abs(fwd - 100.5) < 1e-10

    def test_extrapolation_flat(self, simple_curve):
        """Test extrapolation beyond curve."""
        # Before first pillar - extrapolates
        fwd_before = simple_curve.price(0.1)
        # Linear extrapolation from first two points
        assert fwd_before < 100.0  # Extrapolates backward

        # After last pillar - extrapolates
        fwd_after = simple_curve.price(3.0)
        assert fwd_after > 108.0  # Extrapolates forward

    def test_shift_additive(self, simple_curve):
        """Test additive shift."""
        shifted = simple_curve.shift(5.0, additive=True)
        assert abs(shifted.price(0.25) - 105.0) < 1e-10
        assert abs(shifted.price(1.0) - 108.0) < 1e-10

    def test_shift_multiplicative(self, simple_curve):
        """Test multiplicative shift."""
        shifted = simple_curve.shift(1.05, additive=False)
        assert abs(shifted.price(0.25) - 100.0 * 1.05) < 1e-10
        assert abs(shifted.price(1.0) - 103.0 * 1.05) < 1e-10

    def test_negative_shift(self, simple_curve):
        """Test negative additive shift."""
        shifted = simple_curve.shift(-10.0, additive=True)
        assert abs(shifted.price(0.25) - 90.0) < 1e-10

    def test_pillars_property(self, simple_curve):
        """Test forward_times property returns correct values."""
        pillars = simple_curve.forward_times
        assert len(pillars) == 4
        assert list(pillars) == [0.25, 0.5, 1.0, 2.0]

    def test_prices_property(self, simple_curve):
        """Test forward_prices property returns correct values."""
        prices = simple_curve.forward_prices
        assert len(prices) == 4
        assert list(prices) == [100.0, 101.0, 103.0, 108.0]

    def test_single_pillar_curve(self):
        """Test curve with single pillar."""
        curve = ForwardCurve(0.0, np.array([1.0]), np.array([100.0]))
        assert abs(curve.price(0.5) - 100.0) < 1e-10
        assert abs(curve.price(2.0) - 100.0) < 1e-10

    def test_empty_curve_raises(self):
        """Test empty curve raises error."""
        with pytest.raises(ValueError):
            ForwardCurve(0.0, np.array([]), np.array([]))

    def test_today_property(self, simple_curve):
        """Test today property."""
        assert simple_curve.today == 0.0

    def test_change_pricing_date(self, simple_curve):
        """Test changing pricing date."""
        new_curve = simple_curve.change_pricing_date(0.5)
        assert new_curve.today == 0.5
        # Prices should be unchanged
        assert abs(new_curve.price(1.0) - 103.0) < 1e-10


class TestVolCurve:
    """Tests for VolCurve class."""

    @pytest.fixture
    def simple_vol_curve(self):
        """Create a simple vol curve."""
        pricing_date = 0.0
        forward_times = np.array([0.25, 0.5, 1.0, 2.0])
        vols = np.array([0.30, 0.28, 0.25, 0.22])
        return VolCurve(pricing_date, forward_times, vols)

    def test_curve_creation(self, simple_vol_curve):
        """Test vol curve can be created."""
        assert simple_vol_curve is not None

    def test_exact_pillar_interpolation(self, simple_vol_curve):
        """Test interpolation at pillar points."""
        assert abs(simple_vol_curve.vol(0.25) - 0.30) < 1e-10
        assert abs(simple_vol_curve.vol(1.0) - 0.25) < 1e-10

    def test_linear_interpolation(self, simple_vol_curve):
        """Test linear interpolation between pillars."""
        # Midpoint between 0.25 and 0.5 should give (0.30 + 0.28) / 2
        vol = simple_vol_curve.vol(0.375)
        assert abs(vol - 0.29) < 1e-10

    def test_extrapolation(self, simple_vol_curve):
        """Test extrapolation beyond curve."""
        # Extrapolation uses scipy's extrapolate
        vol_before = simple_vol_curve.vol(0.1)
        assert vol_before > 0  # Should be positive

        vol_after = simple_vol_curve.vol(5.0)
        assert vol_after > 0  # Should be positive

    def test_additive_shift(self, simple_vol_curve):
        """Test additive vol shift."""
        shifted = simple_vol_curve.shift(0.05, additive=True)
        assert abs(shifted.vol(0.25) - 0.35) < 1e-10
        assert abs(shifted.vol(1.0) - 0.30) < 1e-10

    def test_multiplicative_shift(self, simple_vol_curve):
        """Test multiplicative vol shift."""
        shifted = simple_vol_curve.shift(1.1, additive=False)
        assert abs(shifted.vol(0.25) - 0.30 * 1.1) < 1e-10

    def test_term_structure_of_vol(self, simple_vol_curve):
        """Test vol term structure (decreasing in this case)."""
        vol_1m = simple_vol_curve.vol(1/12)
        vol_1y = simple_vol_curve.vol(1.0)
        vol_2y = simple_vol_curve.vol(2.0)
        # This curve has decreasing vols (beyond extrapolation effects)
        assert vol_1y >= vol_2y

    def test_today_property(self, simple_vol_curve):
        """Test today property."""
        assert simple_vol_curve.today == 0.0

    def test_forward_times_property(self, simple_vol_curve):
        """Test forward_times property."""
        times = simple_vol_curve.forward_times
        assert len(times) == 4
        assert list(times) == [0.25, 0.5, 1.0, 2.0]

    def test_implied_vols_property(self, simple_vol_curve):
        """Test implied_vols property."""
        vols = simple_vol_curve.implied_vols
        assert len(vols) == 4
        assert list(vols) == [0.30, 0.28, 0.25, 0.22]


class TestCurveIntegration:
    """Integration tests for curves."""

    def test_forward_vol_consistency(self):
        """Test forward and vol curves work together."""
        pricing_date = 0.0
        fwd_pillars = np.array([0.25, 0.5, 1.0])
        fwd_prices = np.array([100.0, 102.0, 105.0])
        fwd_curve = ForwardCurve(pricing_date, fwd_pillars, fwd_prices)

        vol_pillars = np.array([0.25, 0.5, 1.0])
        vols = np.array([0.25, 0.23, 0.20])
        vol_curve = VolCurve(pricing_date, vol_pillars, vols)

        # Can query both at same expiry
        T = 0.75
        F = fwd_curve.price(T)
        vol = vol_curve.vol(T)

        assert F > 0
        assert vol > 0

    def test_curve_shift_for_greeks(self):
        """Test curve shifting for Greek calculations."""
        pricing_date = 0.0
        fwd_curve = ForwardCurve(pricing_date, np.array([1.0]), np.array([100.0]))
        vol_curve = VolCurve(pricing_date, np.array([1.0]), np.array([0.20]))

        # For delta: shift forward
        fwd_up = fwd_curve.shift(1.0, additive=True)
        fwd_down = fwd_curve.shift(-1.0, additive=True)

        assert abs(fwd_up.price(1.0) - 101.0) < 1e-10
        assert abs(fwd_down.price(1.0) - 99.0) < 1e-10

        # For vega: shift vol
        vol_up = vol_curve.shift(0.01, additive=True)
        vol_down = vol_curve.shift(-0.01, additive=True)

        assert abs(vol_up.vol(1.0) - 0.21) < 1e-10
        assert abs(vol_down.vol(1.0) - 0.19) < 1e-10


class TestInterpolationTypes:
    """Tests for different interpolation types."""

    def test_linear_interpolation(self):
        """Test linear interpolation."""
        curve = ForwardCurve(
            0.0,
            np.array([0.5, 1.0]),
            np.array([100.0, 110.0]),
            interp_type=PriceInterpType.LINEAR
        )
        # Midpoint should be 105
        assert abs(curve.price(0.75) - 105.0) < 1e-10

    def test_log_linear_interpolation(self):
        """Test log-linear interpolation."""
        curve = ForwardCurve(
            0.0,
            np.array([0.5, 1.0]),
            np.array([100.0, 121.0]),  # Growth rate easier to verify
            interp_type=PriceInterpType.LOG_LINEAR
        )
        # Log-linear: ln(p) interpolates linearly
        mid_price = curve.price(0.75)
        expected = np.sqrt(100.0 * 121.0)  # Geometric mean
        assert abs(mid_price - expected) < 1e-10

    def test_exact_interpolation(self):
        """Test exact (no interpolation) mode."""
        curve = ForwardCurve(
            0.0,
            np.array([0.5, 1.0]),
            np.array([100.0, 110.0]),
            interp_type=PriceInterpType.EXACT
        )
        # Should return nearest pillar
        assert abs(curve.price(0.6) - 100.0) < 1e-10
        assert abs(curve.price(0.8) - 110.0) < 1e-10
