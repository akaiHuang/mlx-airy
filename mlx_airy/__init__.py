"""
mlx-airy: GPU-accelerated Airy functions for Apple Silicon.

Provides fast evaluation of Airy functions Ai(x), Ai'(x), Bi(x), Bi'(x)
— solutions to the Airy differential equation y'' - xy = 0 —
on Apple GPU via MLX.

Author: Sheng-Kai Huang, 2026
"""

from .airy import airy

__version__ = "0.1.0"
__author__ = "Sheng-Kai Huang"

__all__ = ["airy"]
