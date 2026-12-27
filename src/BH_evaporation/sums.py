"""Sums over partial waves, and the thermal emission built from them."""
import numpy as np

from . import fast
from .equations import channels


def wave_sum(spin, x, mu=0.0, small=1e-12):
    """Sum of weight * Gamma over all waves, for an array of energies x."""
    x = np.atleast_1d(np.asarray(x, float))
    total, active, ell = np.zeros(len(x)), np.ones(len(x), bool), spin
    while active.any():
        term = np.zeros(len(x))
        for sign, weight in channels(spin, ell):
            term[active] += weight*fast.transmission(spin, x[active], mu, ell, sign).Gamma
        total += term
        # Past the barrier (ell > 3 x) the terms only fall, so a small one ends the sum.
        active &= (term > small*total) | (ell <= 3*x + spin + 1)
        ell += 1
    return total


def occupation(spin, x):
    """Thermal factor for the Hawking temperature 1/(4 pi)."""
    return 1/(np.expm1(4*np.pi*x) if spin % 1 == 0 else np.exp(4*np.pi*x) + 1)


def power(spin, mu=0.0, cut=None, nodes=60):
    """Radiated power per spin state, (5835), in units of hbar c^2 / r_s^2.

    cut : lower limit of the energy integral (default mu). With mu = 0 and
          cut = m this is the massless-table shortcut (5836).
    """
    low = mu if cut is None else cut
    t, w = np.polynomial.legendre.leggauss(nodes)
    total = 0.0
    for a, b in ((0, 0.25), (0.25, 1), (1, 3.5)):
        s, p = (t + 1)/2, 3 if a == 0 else 1       # more points near the threshold, (5845)
        x = low + a + (b - a)*s**p
        total += np.sum(w*(b - a)/2*p*s**(p - 1) * x*occupation(spin, x)*wave_sum(spin, x, mu))
    return total/(2*np.pi)
