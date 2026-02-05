"""
Core components for commodities analytics.

This module contains:
- distributions: Probability distributions and pricing laws (Lognormal, Normal, SABR, Heston, SVI)
- curves: Forward and discount curves
- dates: Day count conventions and calendars
- math: Numerical integration, root finding, and optimization
"""

from . import distributions
from . import curves
from . import dates
from . import math

__all__ = ["distributions", "curves", "dates", "math"]
