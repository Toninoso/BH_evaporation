"""Total emission of a Schwarzschild hole, summed over particles."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import BarycentricInterpolator

from . import kerr, native, proca
from .physical import C, G, temperature
from .sums import occupation

HBAR_SI = 1.054571817e-34                  # J s
RATE = HBAR_SI*C**4/G**2                   # kg^3/s: dM/dt = -alpha RATE/M^2, (5848)
Z_MAX = 45.0                               # a particle this heavy is not emitted (e^-45)

# name: (spin, spin states with colours and antiparticles, rest energy in GeV), as in BlackHawk 1.0 and 3.0
PARTICLES = {
    "photon": (1, 2, 0.0), "gluon": (1, 16, 0.2), "W": (1, 6, 80.403), "Z": (1, 3, 91.1876),
    "Higgs": (0, 1, 125.03), "graviton": (2, 2, 0.0), "neutrinos": (0.5, 6, 0.0),
    "electron": (0.5, 4, 0.5109989461e-3), "muon": (0.5, 4, 0.1056583745), "tau": (0.5, 4, 1.77686),
    "up": (0.5, 12, 2.2e-3), "down": (0.5, 12, 4.7e-3), "strange": (0.5, 12, 0.096),
    "charm": (0.5, 12, 1.27), "bottom": (0.5, 12, 4.18), "top": (0.5, 12, 173.21)}


# For kT well below 0.2 GeV: pions instead of quarks and gluons
COOL_PARTICLES = {k: v for k, v in PARTICLES.items() if k in ("photon", "graviton", "neutrinos", "electron", "muon")}
COOL_PARTICLES |= {"neutral pion": (0, 1, 0.1349768), "charged pions": (0, 2, 0.13957039)}


def powers(spin, mu, cut=None, nodes=60):
    """sums.power(spin, mu, cut)/4 for arrays mu and cut, with all waves of one ell in a single C++ call."""
    mu = np.asarray(mu, float)
    low = mu if cut is None else np.asarray(cut, float)
    t, w = np.polynomial.legendre.leggauss(nodes)
    s, x, weight = (t + 1)/2, [], []
    for a, b in ((0, 0.25), (0.25, 1), (1, 3.5)):
        p = 3 if a == 0 else 1                             # (5845)
        x.append(a + (b - a)*s**p)
        weight.append(w*(b - a)/2*p*s**(p - 1))
    x = (low[:, None] + np.concatenate(x)).ravel()
    weight, m = np.tile(np.concatenate(weight), len(mu)), np.repeat(mu, 3*nodes)
    total, active, ell = np.zeros(len(x)), np.arange(len(x)), spin
    while len(active):
        term = np.zeros(len(active))
        for sign in ((1, -1) if spin == 0.5 else (1,)):
            term += (kerr.transmission(1.5, x[active], 0.0, ell, 0.5) if spin == 1.5
                     else native.transmission(spin, x[active], m[active], ell, sign).Gamma)
        term *= ell + 0.5 if spin == 0.5 else 2*ell + 1
        total[active] += term
        active = active[(term > 1e-12*total[active]) | (ell <= 3*x[active] + spin + 1)]
        ell += 1
    return (weight*x*occupation(spin, x)*total).reshape(len(mu), -1).sum(1)/(8*np.pi)


@lru_cache(maxsize=None)
def _curve(spin, solved, nodes=170):
    """ln p_s(z) between 0 and Z_MAX, as a polynomial through Chebyshev points."""
    z = Z_MAX*(1 + np.cos(np.pi*np.arange(nodes)/(nodes - 1)))/2
    mu = z/(4*np.pi)
    p = powers(spin, mu) if solved else powers(spin, 0*mu, cut=mu)
    return BarycentricInterpolator(z, np.log(p))


def state_power(spin, z, rule="exact"):
    """p_s(z) in units of hbar c^6/(G M)^2. rule: "exact", "v3" (5849) or "v1" (5850)."""
    if rule not in ("exact", "v3", "v1"):
        raise ValueError('rule must be "exact", "v3" or "v1"')
    z = np.asarray(z, float)
    solved = rule == "exact" and spin in (0, 0.5)          # spin 1 with mass is in proca.py and gluon.py
    p = np.exp(_curve(spin, solved)(np.minimum(z, Z_MAX)))
    return np.where(z < (1 if rule == "v1" else Z_MAX), p, 0.0)


def alpha(M, rule="all", particles=PARTICLES):
    """alpha(M) of (5847) for one mass or an array of masses in kilograms.

    rule : "all"   solves every particle with its mass, (6011). The others are for comparisons:
           "full"  uses the shortcut (5849) for the gluon: massless waves, cut off at E = m c^2
           "exact" uses it for W and Z too
           "v3"    uses it for all particles, as BlackHawk 3.0 does; "v1" is the rule of BlackHawk 1.0, (5850)
    """
    kT = temperature(np.asarray(M, float))
    if rule == "all":                                      # the gluon solved with its mass as well, (6011)
        from . import gluon
        rest = {name: v for name, v in particles.items() if name != "gluon"}
        return alpha(M, "full", rest) + (gluon.power(gluon.MASS/kT) if "gluon" in particles else 0)
    if rule == "full":
        return sum(g*(proca.state_power(m/kT) if name in ("W", "Z") else state_power(spin, m/kT, "exact"))
                   for name, (spin, g, m) in particles.items())
    return sum(g*state_power(spin, m/kT, rule) for spin, g, m in particles.values())


def alpha_realistic(M, rule="all", switch=0.2):
    """alpha(M) with quarks and gluons for kT > switch (GeV), and with pions instead below it, (5852)."""
    M = np.asarray(M, float)
    return np.where(temperature(M) > switch, alpha(M, rule), alpha(M, rule, COOL_PARTICLES))


def lifetimes(alpha_of_M, largest=1e14, smallest=1.0, panels=4000, jumps=(0.2,)):
    """Masses in kg and the lifetimes in seconds of holes that start with them, (5851).

    jumps : temperatures kT in GeV where alpha_of_M jumps. The integral is split there: the nearest mass of the grid is moved to the jump.
            The default is the switch of `alpha_realistic`, and it does no harm to an alpha without a jump.
    """
    edge = np.linspace(np.log(smallest), np.log(largest), panels + 1)
    for kT in jumps:
        place = np.log(temperature(1.0)/kT)
        if panels > 1 and edge[0] < place < edge[-1]:
            edge[1 + np.argmin(abs(edge[1:-1] - place))] = place
    t, w = np.polynomial.legendre.leggauss(4)
    half = np.diff(edge)[:, None]/2
    M = np.exp(edge[:-1, None] + half*(1 + t))
    part = (half*w*M**3/alpha_of_M(M)).sum(1)/RATE
    return np.exp(edge), np.concatenate([[0], np.cumsum(part)])
