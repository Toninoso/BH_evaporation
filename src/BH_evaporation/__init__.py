"""Hawking radiation of black holes, rotating or not: transmission of every wave, emission rates and lifetimes.

Start with transmission() and spectrum(). The modules behind them can be used directly, see docs/manual.md.
"""
from .api import particles, spectrum, transmission
from .version import __version__

__all__ = ["__version__", "particles", "spectrum", "transmission"]
