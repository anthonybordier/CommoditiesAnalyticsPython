"""
Monte Carlo pricing engine.

Based on Cortex Finance/MC module.

Contains:
- engine: Main Monte Carlo engine
- path_generator: Brownian motion path generation
- variance_reduction: Antithetic, control variates, importance sampling
- random: Random number generators (Sobol, Mersenne Twister)
"""

from .engine import MCEngine, MCResult
from .path_generator import PathGenerator, BrownianBridge
from .variance_reduction import AntitheticVariates, ControlVariates

__all__ = [
    "MCEngine",
    "MCResult",
    "PathGenerator",
    "BrownianBridge",
    "AntitheticVariates",
    "ControlVariates",
]
