"""
Financial products and instruments.

This module contains:
- vanilla: Standard products (forwards, swaps, European options, Asian options, swaptions)
- exotic: Exotic products (barriers, accumulators, range accruals)
"""

from . import vanilla
from . import exotic

__all__ = ["vanilla", "exotic"]
