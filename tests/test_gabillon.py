"""
Unit tests for Gabillon 2-factor model.

Tests variance, covariance, correlation, and forward reconstruction.
"""

import pytest
import numpy as np

from models.gabillon.gab2_c import (
    Gab2CModel,
    Gab2CParams,
    gab2_variance,
    gab2_covariance,
    gab2_correlation_matrix,
)


class TestGab2Variance:
    """Tests for Gabillon 2-factor variance calculations."""

    def test_variance_positive(self):
        """Test variance is always positive."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        for t_start in [0.0]:
            for t_end in [0.25, 0.5, 1.0, 2.0]:
                for T in [t_end, t_end + 0.5, t_end + 1.0]:
                    var = gab2_variance(t_start, t_end, T, mean_rev, corr, sigma_short, sigma_long)
                    assert var >= 0, f"Negative variance at t_end={t_end}, T={T}"

    def test_variance_zero_at_zero_time(self):
        """Test variance is zero when t_start = t_end."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        var = gab2_variance(0.0, 0.0, 1.0, mean_rev, corr, sigma_short, sigma_long)
        assert abs(var) < 1e-10

    def test_variance_increases_with_time(self):
        """Test variance increases with end time."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        T = 2.0
        var_1 = gab2_variance(0.0, 0.5, T, mean_rev, corr, sigma_short, sigma_long)
        var_2 = gab2_variance(0.0, 1.0, T, mean_rev, corr, sigma_short, sigma_long)
        assert var_2 > var_1

    def test_variance_decreases_with_expiry(self):
        """Test variance decreases as expiry increases (Samuelson effect)."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        t_end = 0.5
        var_1y = gab2_variance(0.0, t_end, 1.0, mean_rev, corr, sigma_short, sigma_long)
        var_2y = gab2_variance(0.0, t_end, 2.0, mean_rev, corr, sigma_short, sigma_long)
        # Deferred contracts have lower variance (Samuelson effect)
        assert var_2y < var_1y

    def test_variance_converges_to_long_vol(self):
        """Test variance converges to sigma_l^2 * t for very distant expiries."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        t_end = 1.0
        T = 50.0  # Very distant expiry
        var = gab2_variance(0.0, t_end, T, mean_rev, corr, sigma_short, sigma_long)
        expected = sigma_long**2 * t_end  # Long-term variance
        # Should be close to long-term vol
        assert abs(var / expected - 1.0) < 0.1


class TestGab2Covariance:
    """Tests for Gabillon 2-factor covariance calculations."""

    def test_covariance_equals_variance_same_expiry(self):
        """Test Cov(F_T, F_T) = Var(F_T)."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        t_start, t_end, T = 0.0, 0.5, 2.0
        var = gab2_variance(t_start, t_end, T, mean_rev, corr, sigma_short, sigma_long)
        cov = gab2_covariance(t_start, t_end, T, T, mean_rev, corr, sigma_short, sigma_long)
        assert abs(cov - var) < 1e-10

    def test_covariance_symmetry(self):
        """Test Cov(F_T1, F_T2) = Cov(F_T2, F_T1)."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        t_start, t_end, T1, T2 = 0.0, 0.5, 1.0, 2.0
        cov_12 = gab2_covariance(t_start, t_end, T1, T2, mean_rev, corr, sigma_short, sigma_long)
        cov_21 = gab2_covariance(t_start, t_end, T2, T1, mean_rev, corr, sigma_short, sigma_long)
        assert abs(cov_12 - cov_21) < 1e-10

    def test_covariance_positive(self):
        """Test covariance is positive for typical parameters."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.15
        t_start, t_end = 0.0, 0.5
        for T1 in [1.0, 2.0]:
            for T2 in [1.0, 2.0]:
                cov = gab2_covariance(t_start, t_end, T1, T2, mean_rev, corr, sigma_short, sigma_long)
                assert cov > 0


class TestGab2CorrelationMatrix:
    """Tests for Gabillon 2-factor correlation matrix calculations."""

    def test_correlation_diagonal_is_one(self):
        """Test correlation matrix diagonal is 1."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=0.5)
        contracts = np.array([12, 18, 24, 36])  # Months (further out to satisfy dt < T)
        dt = 0.5
        corr_matrix = gab2_correlation_matrix(dt, contracts, params)

        # Diagonal should be 1
        assert np.allclose(np.diag(corr_matrix), 1.0)

    def test_correlation_bounded(self):
        """Test correlation is in [-1, 1]."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=0.5)
        contracts = np.array([12, 18, 24, 36])  # Months (further out to satisfy dt < T)
        dt = 0.5
        corr_matrix = gab2_correlation_matrix(dt, contracts, params)

        # Use tolerance for floating point comparison
        assert np.all(corr_matrix >= -1 - 1e-10)
        assert np.all(corr_matrix <= 1 + 1e-10)

    def test_correlation_high_for_nearby_contracts(self):
        """Test correlation is high for nearby contracts."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=0.5)
        contracts = np.array([12, 13])  # Adjacent months (further out to satisfy dt < T)
        dt = 0.5
        corr_matrix = gab2_correlation_matrix(dt, contracts, params)

        # Adjacent months should be highly correlated
        assert corr_matrix[0, 1] > 0.9

    def test_correlation_lower_for_distant_contracts(self):
        """Test correlation decreases for more distant contracts."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=0.5)
        contracts = np.array([12, 18, 36])  # Months (further out to satisfy dt < T)
        dt = 0.5
        corr_matrix = gab2_correlation_matrix(dt, contracts, params)

        # Correlation should decrease with distance
        corr_12_18 = corr_matrix[0, 1]
        corr_12_36 = corr_matrix[0, 2]
        assert corr_12_18 > corr_12_36

    def test_correlation_symmetry(self):
        """Test correlation matrix is symmetric."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=0.5)
        contracts = np.array([12, 18, 24, 36])  # Months (further out to satisfy dt < T)
        dt = 0.5
        corr_matrix = gab2_correlation_matrix(dt, contracts, params)

        assert np.allclose(corr_matrix, corr_matrix.T)


class TestGab2CParams:
    """Tests for Gab2CParams dataclass."""

    def test_valid_params(self):
        """Test valid parameters."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=0.5)
        assert params.mean_rev == 1.0
        assert params.vol_short == 0.3
        assert params.vol_long == 0.15
        assert params.corr == 0.5

    def test_negative_mean_rev_raises(self):
        """Test negative mean reversion raises error."""
        with pytest.raises(ValueError):
            Gab2CParams(mean_rev=-1.0, vol_short=0.3, vol_long=0.15, corr=0.5)

    def test_negative_vol_raises(self):
        """Test negative volatility raises error."""
        with pytest.raises(ValueError):
            Gab2CParams(mean_rev=1.0, vol_short=-0.3, vol_long=0.15, corr=0.5)

    def test_invalid_corr_raises(self):
        """Test invalid correlation raises error."""
        with pytest.raises(ValueError):
            Gab2CParams(mean_rev=1.0, vol_short=0.3, vol_long=0.15, corr=1.5)


class TestGab2CModel:
    """Tests for Gab2CModel class."""

    @pytest.fixture
    def model(self):
        """Create a standard Gab2C model."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.30, vol_long=0.15, corr=0.5)
        return Gab2CModel(params)

    def test_model_creation(self, model):
        """Test model can be created."""
        assert model is not None
        assert model.params.vol_short == 0.30
        assert model.params.vol_long == 0.15
        assert model.params.mean_rev == 1.0
        assert model.params.corr == 0.5

    def test_model_variance(self, model):
        """Test model variance method."""
        var = model.calc_variance(0.0, 1.0, 2.0)
        expected = gab2_variance(0.0, 1.0, 2.0, 1.0, 0.5, 0.30, 0.15)
        assert abs(var - expected) < 1e-10

    def test_model_covariance(self, model):
        """Test model covariance method."""
        cov = model.calc_covariance(0.0, 1.0, 2.0, 3.0)
        expected = gab2_covariance(0.0, 1.0, 2.0, 3.0, 1.0, 0.5, 0.30, 0.15)
        assert abs(cov - expected) < 1e-10

    def test_model_n_factors(self, model):
        """Test model has 2 factors."""
        assert model.n_factors() == 2

    def test_model_n_states(self, model):
        """Test model has 2 states."""
        assert model.n_states() == 2

    def test_factor_correlation_matrix(self, model):
        """Test factor correlation matrix."""
        corr = model.factor_correlation_matrix()
        assert corr.shape == (2, 2)
        assert np.allclose(np.diag(corr), 1.0)
        assert corr[0, 1] == 0.5
        assert corr[1, 0] == 0.5


class TestGab2ATMVol:
    """Tests for ATM volatility calculations."""

    @pytest.fixture
    def model(self):
        """Create a standard Gab2C model with adjustment factors."""
        params = Gab2CParams(mean_rev=1.0, vol_short=0.30, vol_long=0.15, corr=0.5)
        model = Gab2CModel(params)

        # Set adjustment factors to match some market vols
        expiries = np.array([0.5, 1.0, 2.0])
        bs_vols = np.array([0.25, 0.22, 0.20])
        fixing_times = expiries.copy()
        model.set_adjustment_factors(expiries, bs_vols, fixing_times)

        return model

    def test_atm_vol_positive(self, model):
        """Test ATM vol is always positive."""
        for T in [0.25, 0.5, 1.0, 2.0]:
            vol = model.calc_model_implied_vol(T, T)
            assert vol > 0

    def test_atm_vol_matches_calibration(self, model):
        """Test ATM vol matches calibrated market vols."""
        # At calibration points, model vol should match market vol
        vol_1y = model.calc_model_implied_vol(1.0, 1.0)
        assert abs(vol_1y - 0.22) < 0.01

    def test_adjustment_factor_interpolation(self, model):
        """Test adjustment factor interpolation."""
        # Between 0.5y and 1.0y
        adj_075 = model.get_adjustment_factor(0.75)
        adj_05 = model.get_adjustment_factor(0.5)
        adj_10 = model.get_adjustment_factor(1.0)

        # Should be between the two
        assert min(adj_05, adj_10) <= adj_075 <= max(adj_05, adj_10)


class TestGab2EdgeCases:
    """Tests for edge cases and parameter limits."""

    def test_zero_short_vol(self):
        """Test with zero short-term vol."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.0, 0.15
        var = gab2_variance(0.0, 1.0, 1.0, mean_rev, corr, sigma_short, sigma_long)
        # Should equal long vol contribution only
        assert var > 0

    def test_zero_long_vol(self):
        """Test with zero long-term vol."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, 0.5, 0.3, 0.0
        var = gab2_variance(0.0, 1.0, 1.0, mean_rev, corr, sigma_short, sigma_long)
        # Should equal short vol contribution only
        assert var > 0

    def test_small_mean_reversion(self):
        """Test with very small mean reversion."""
        mean_rev, corr, sigma_short, sigma_long = 0.01, 0.5, 0.3, 0.15
        var = gab2_variance(0.0, 1.0, 1.0, mean_rev, corr, sigma_short, sigma_long)
        assert var > 0

    def test_high_mean_reversion(self):
        """Test with high mean reversion (fast decay)."""
        mean_rev, corr, sigma_short, sigma_long = 10.0, 0.5, 0.3, 0.15
        var = gab2_variance(0.0, 1.0, 1.0, mean_rev, corr, sigma_short, sigma_long)
        assert var > 0

    def test_negative_correlation(self):
        """Test with negative factor correlation."""
        mean_rev, corr, sigma_short, sigma_long = 1.0, -0.5, 0.3, 0.15
        var = gab2_variance(0.0, 1.0, 1.0, mean_rev, corr, sigma_short, sigma_long)
        assert var >= 0

    def test_correlation_bounds(self):
        """Test with extreme correlations."""
        mean_rev, sigma_short, sigma_long = 1.0, 0.3, 0.15

        # rho = -1
        var_neg = gab2_variance(0.0, 1.0, 1.0, mean_rev, -1.0, sigma_short, sigma_long)
        assert var_neg >= 0

        # rho = +1
        var_pos = gab2_variance(0.0, 1.0, 1.0, mean_rev, 1.0, sigma_short, sigma_long)
        assert var_pos >= 0
