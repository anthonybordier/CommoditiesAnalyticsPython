"""
Mathematical utilities for analytics.

This module contains:
- integration: Numerical integration (Gauss-Legendre, Fourier)
- root_finding: Root finding algorithms (Brent, Newton)
- optimization: Optimization algorithms (Simplex, L-BFGS)
"""

from .integration import gauss_legendre, romberg_integration
from .root_finding import brent, newton
from .optimization import simplex_minimize, minimize

__all__ = [
    "gauss_legendre",
    "romberg_integration",
    "brent",
    "newton",
    "simplex_minimize",
    "minimize",
]
