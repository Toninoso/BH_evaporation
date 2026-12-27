"""Photons from the particles that a hole emits. Energies in GeV, masses of holes in kg.

Below kT = 0.2 GeV: direct photons, decays of pions and muons, and the radiation of suddenly created charges.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import Chebyshev

from .evaporation import COOL_PARTICLES
from .physical import emission_rate, temperature

ALPHA = 1/137.035999
PION = COOL_PARTICLES["neutral pion"][2]
CHARGED_PION, MUON, ELECTRON = (COOL_PARTICLES[name][2] for name in ("charged pions", "muon", "electron"))
R = (ELECTRON/MUON)**2
MUON_RAPIDITY = np.log(CHARGED_PION/MUON)                  # of the muon from a pion at rest
PION_FACTOR = 0.98823 + 0.01174/2                          # photons per neutral pion, divided by 2


def _gauss(low, high, nodes, width):
    """Gauss-Legendre points between the arrays low and high, in pieces no wider than width: shape (len(low), points)."""
    low, length = np.atleast_1d(low), np.atleast_1d(high - low)
    pieces = max(1, int(np.ceil(length.max()/width)))
    t, w = np.polynomial.legendre.leggauss(nodes)
    s = ((np.arange(pieces)[:, None] + (t + 1)/2)/pieces).ravel()
    return low[:, None] + length[:, None]*s, length[:, None]*np.tile(w/2/pieces, pieces)


def two_photons(E, spectrum, m, highest, nodes=24, width=0.25):
    """Photon spectrum at the energies E when each particle of mass m decays into two photons, (5926).

    spectrum(energies) is the spectrum of the particles. It must be negligible above the energy `highest`.
    """
    E, top = np.atleast_1d(np.asarray(E, float)), np.arccosh(highest/m)
    eta, weight = _gauss(np.minimum(abs(np.log(2*E/m)), top), np.full(len(E), top), nodes, width)
    return 2*(weight*spectrum((m*np.cosh(eta)).ravel()).reshape(eta.shape)).sum(1)


# --- The hole's spectra as smooth curves ---
@lru_cache(maxsize=None)
def _curve(spin, m, M, points=600):
    """ln(particles per second per GeV, one spin state) + E/kT as a polynomial in eta, E = m cosh(eta) up to m + 44 kT, (5928)."""
    kT = temperature(M)

    def values(eta):
        E = m*np.cosh(eta)
        return np.log(emission_rate(spin, M, E, m)) + E/kT
    return Chebyshev.interpolate(values, points - 1, [0, np.arccosh(1 + 44*kT/m)])


def rate(name, M, E):
    """Particles of COOL_PARTICLES with mass, per second per GeV, all spin states, for m <= E <= m + 44 kT."""
    spin, states, m = COOL_PARTICLES[name]
    E = np.asarray(E, float)
    return states*np.exp(_curve(spin, m, float(M))(np.arccosh(np.maximum(E/m, 1.0))) - E/temperature(M))


@lru_cache(maxsize=None)
def _fold_curve(name, M, points=300):
    """ln F(u) + m cosh(u)/kT of (5929) as a polynomial in u, up to E = m + 36 kT."""
    m, kT = COOL_PARTICLES[name][2], temperature(M)
    top = np.arccosh(1 + 44*kT/m)

    def values(u):
        eta, weight = _gauss(u, np.full(len(u), top), 24, 0.25)
        E = m*np.cosh(eta)
        return np.log(m/2*(weight*rate(name, M, E.ravel()).reshape(E.shape)).sum(1)) + m*np.cosh(u)/kT
    return Chebyshev.interpolate(values, points - 1, [0, np.arccosh(1 + 36*kT/m)])


def decay_photons(name, M, E, g, highest, nodes=16, width=0.25):
    """(5929): photons per second per GeV when each particle gives the spectrum g(epsilon) at rest, 0 < epsilon < highest."""
    E, curve = np.atleast_1d(np.asarray(E, float)), _fold_curve(name, float(M))
    m, kT, top, out = COOL_PARTICLES[name][2], temperature(M), curve.domain[1], np.zeros(np.size(E))
    here = np.log(E)
    for low, high in ((here - top, np.minimum(here, np.log(highest))), (here, np.minimum(here + top, np.log(highest)))):
        ok = high > low
        if ok.any():
            t, weight = _gauss(low[ok], high[ok], nodes, width)
            u = np.minimum(abs(here[ok][:, None] - t), top)
            out[ok] += (weight*g(np.exp(t))*np.exp(curve(u) - m*np.cosh(u)/kT)).sum(1)
    return out


# --- Decays at rest ---
MUON_END = MUON/2*(1 - R)


def muon_at_rest(e):
    """Photons per GeV from one muon at rest, (5930)."""
    e = np.asarray(e, float)
    y = np.minimum(2*e/MUON, 1 - R)
    out = 2*ALPHA/(3*np.pi*MUON*y)*((3 - 5*y + 6*y**2 - 6*y**3 + 2*y**4)*np.log((1 - y)/R)
                                    + (1 - y)/12*(-102 + 46*y - 101*y**2 + 55*y**3))
    return np.where(e < MUON_END, np.maximum(out, 0), 0.0)


def charged_pion_at_rest(e):
    """Photons per GeV from one charged pion at rest, by way of its muon, (5932)."""
    e = np.asarray(e, float)
    low = np.log(e.ravel()) - MUON_RAPIDITY
    high = np.minimum(low + 2*MUON_RAPIDITY, np.log(MUON_END))
    t, weight = _gauss(np.minimum(low, high), high, 24, 1.0)
    return (weight*muon_at_rest(np.exp(t))).sum(1).reshape(e.shape)/(2*np.sinh(MUON_RAPIDITY))


CHARGED_PION_END = MUON_END*np.exp(MUON_RAPIDITY)


# --- A charge that starts suddenly ---
def sudden_charge(spin, E, w, m):
    """Photons per GeV at the energy w from one charge that gets the total energy E, (5933)."""
    after = np.maximum(E - w, m)
    p, q = np.sqrt((E - m)*(E + m)), np.sqrt((after - m)*(after + m))
    S = (E*E + after*after)/E if spin == 0.5 else 2*after  # times 1/q, which cancels with the q in front
    return ALPHA/(np.pi*w*p)*(S*np.arccosh(after/m) - 2*q)


def fast_charge(spin, E, w, m):
    """The approximation for fast particles (5934), as used by Coogan and others (2021)."""
    x = np.minimum(w/E, 1.0)
    P = (1 + (1 - x)**2)/x if spin == 0.5 else 2*(1 - x)/x
    return ALPHA/(2*np.pi*E)*P*np.maximum(np.log(np.maximum(4*E*E*(1 - x)/m**2, 1e-300)) - 1, 0)


def charge_photons(name, M, E, formula=sudden_charge, nodes=24, width=0.25):
    """Photons per second per GeV radiated while the hole creates its charged particles."""
    spin, _, m = COOL_PARTICLES[name]
    E, last = np.atleast_1d(np.asarray(E, float)), m + 44*temperature(M)
    out, ok = np.zeros(len(E)), E < last - m
    if ok.any():
        w = E[ok][:, None]                                 # integrate over eta of the particle after the emission
        eta, weight = _gauss(np.zeros(ok.sum()), np.arccosh((last - E[ok])/m), nodes, width)
        total = m*np.cosh(eta) + w
        out[ok] = (weight*m*np.sinh(eta)*rate(name, M, total.ravel()).reshape(total.shape)*formula(spin, total, w, m)).sum(1)
    return out


# --- All sources ---
def pion_rate(M, E):
    """Neutral pions per second per GeV from a hole of M kg."""
    return rate("neutral pion", M, E)


def pion_photons(M, E, **options):
    """Photons per second per GeV from the neutral pions of a hole of M kg, if all decay into two photons."""
    return two_photons(E, lambda e: pion_rate(M, e), PION, PION + 44*temperature(M), **options)


def direct_photons(M, E):
    """Photons per second per GeV that come straight from the hole."""
    E = np.atleast_1d(np.asarray(E, float))
    rate, ok = np.zeros(len(E)), E < 60*temperature(M)     # above that nothing is left
    rate[ok] = 2*emission_rate(1, M, E[ok])
    return rate


def cool_photons(M, E, formula=sudden_charge):
    """All photons of a hole with kT < 0.2 GeV, per second per GeV: a dictionary with one entry for each source."""
    return {"direct": direct_photons(M, E), "neutral pions": PION_FACTOR*pion_photons(M, E),
            "muon decay": decay_photons("muon", M, E, muon_at_rest, MUON_END),
            "charged pion decay": decay_photons("charged pions", M, E, charged_pion_at_rest, CHARGED_PION_END),
            "created electrons": charge_photons("electron", M, E, formula), "created muons": charge_photons("muon", M, E, formula),
            "created pions": charge_photons("charged pions", M, E, formula)}
