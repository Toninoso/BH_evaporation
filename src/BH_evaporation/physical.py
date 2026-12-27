"""Hawking emission in physical units: kilograms, GeV, seconds."""
import numpy as np

from .sums import occupation, wave_sum

G = 6.67430e-11                 # m^3 kg^-1 s^-2
C = 299792458.0                 # m/s
HBAR = 6.582119569e-25          # GeV s
HBAR_C = HBAR*C                 # GeV m


def radius(M):
    """Schwarzschild radius in metres for M in kilograms."""
    return 2*G*M/C**2


def temperature(M):
    """Hawking temperature kT in GeV."""
    return HBAR_C/(4*np.pi*radius(M))


def emission_rate(spin, M, E, m=0.0):
    """Particles per second per GeV for one spin state, (5838).

    M in kilograms; E (one value or an array) and m in GeV.
    Returns 0 where E is below the rest energy m.
    """
    E = np.atleast_1d(np.asarray(E, float))
    scale, rate = radius(M)/HBAR_C, np.zeros(len(E))
    ok = E > m
    if ok.any():
        x = scale*E[ok]
        rate[ok] = occupation(spin, x)*wave_sum(spin, x, scale*m)/(2*np.pi*HBAR)
    return rate


def totals(spin, M, m=0.0, nodes=60):
    """(particles per second, GeV per second) for one spin state."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    kT, number, energy = temperature(M), 0.0, 0.0
    for a, b in ((0, 3), (3, 12), (12, 44)):
        s, p = (t + 1)/2, 3 if a == 0 else 1       # more points near the threshold, (5845)
        E = m + kT*(a + (b - a)*s**p)
        part = w*kT*(b - a)/2*p*s**(p - 1)*emission_rate(spin, M, E, m)
        number, energy = number + part.sum(), energy + (part*E).sum()
    return number, energy
