"""
Pytest configuration and common fixtures.
"""

import pytest
import numpy as np


@pytest.fixture
def standard_market_params():
    """Standard market parameters for testing."""
    return {
        "forward": 100.0,
        "strike": 100.0,
        "vol": 0.20,
        "time": 1.0,
        "discount_factor": 0.95
    }


@pytest.fixture
def gabillon_params():
    """Standard Gabillon model parameters."""
    return {
        "sigma_short": 0.30,
        "sigma_long": 0.15,
        "kappa": 1.0,
        "rho_inf": 0.5
    }


@pytest.fixture
def sabr_params():
    """Standard SABR parameters."""
    return {
        "alpha": 0.5,
        "beta": 1.0,
        "rho": -0.2,
        "shift": 0.0
    }


@pytest.fixture
def heston_params():
    """Standard Heston parameters."""
    return {
        "v0": 0.04,
        "kappa": 2.0,
        "theta": 0.04,
        "sigma": 0.5,
        "rho": -0.7
    }


@pytest.fixture
def forward_curve_data():
    """Sample forward curve data."""
    return {
        "pillars": [1/12, 3/12, 6/12, 1.0, 2.0],
        "prices": [100.0, 101.0, 102.0, 103.0, 105.0]
    }


@pytest.fixture
def vol_curve_data():
    """Sample vol curve data."""
    return {
        "pillars": [1/12, 3/12, 6/12, 1.0, 2.0],
        "vols": [0.30, 0.28, 0.26, 0.25, 0.23]
    }


@pytest.fixture(autouse=True)
def set_random_seed():
    """Set random seed for reproducibility."""
    np.random.seed(42)
    yield


def pytest_configure(config):
    """Configure pytest markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
