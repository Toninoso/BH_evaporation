"""Photons from quarks, gluons and heavy particles with PYTHIA. Energies in GeV.

The table holds photons and muons per particle, (5937). Needs the Python package pythia8mc to make it, not to read it.
"""
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE = Path(__file__).parent / "data" / "pythia_photons.npz"
CODES = {"down": 1, "up": 2, "strange": 3, "charm": 4, "bottom": 5, "top": 6, "gluon": 21, "tau": 15, "Z": 23, "W": 24, "Higgs": 25}
ENERGIES = np.geomspace(1, 1000, 16)                       # of the particle
EDGES = np.geomspace(1e-5, 1e3, 161)                       # of the photon: 20 bins for a factor of 10
FAR_DECAYS = (211, 321, 130, 2112)                         # charged pions and kaons, long-lived kaons, neutrons


def generator(seed, laboratory=False):
    """PYTHIA without a collision: we put the particles in ourselves. laboratory=True keeps long-lived particles, as detectors see them."""
    import pythia8mc
    pythia = pythia8mc.Pythia("", False)
    settings = ["Print:quiet = on", "ProcessLevel:all = off", "Random:setSeed = on", f"Random:seed = {seed}", "13:mayDecay = off"]
    if not laboratory:
        settings += [f"{code}:mayDecay = on" for code in FAR_DECAYS]
    for line in settings:
        if not pythia.readString(line):
            raise RuntimeError(f"PYTHIA does not know the setting {line}")
    if not pythia.init():
        raise RuntimeError("PYTHIA did not start")
    return pythia


def fill(pythia, code, energy):
    """One event: a particle and its antiparticle fly apart, each with this energy. False if PYTHIA gives up."""
    event, m = pythia.event, pythia.particleData.m0(code)
    p = np.sqrt(max(energy**2 - m**2, 0.0))
    event.reset()
    if code == 21:
        colours, other = ((101, 102), (102, 101)), code
    elif code <= 6:
        colours, other = ((101, 0), (0, 101)), -code
    else:
        colours, other = ((0, 0), (0, 0)), code if code in (23, 25) else -code
    first = event.append(code, 23, *colours[0], 0.0, 0.0, float(p), float(energy), m)
    second = event.append(other, 23, *colours[1], 0.0, 0.0, -float(p), float(energy), m)
    event[first].scale(float(energy))
    event[second].scale(float(energy))
    pythia.forceTimeShower(first, second, float(energy))
    return pythia.next()


def simulate(job):
    """(photons in each bin, muons in each bin, events, share of the energy in photons, worst energy error) for one job."""
    code, energy, events, seed = job
    pythia, photons, muons, good, worst = generator(seed), [], [], 0, 0.0
    for _ in range(events):
        if not fill(pythia, code, energy):
            continue
        good, total = good + 1, 0.0
        for particle in pythia.event:
            if particle.isFinal():
                e, kind = particle.e(), particle.idAbs()
                total += e
                if kind == 22:
                    photons.append(e)
                elif kind == 13:
                    muons.append(e)
        worst = float(np.maximum(worst, abs(total/(2*energy) - 1)))
    return np.histogram(photons, EDGES)[0], np.histogram(muons, EDGES)[0], good, sum(photons)/(2*energy*max(good, 1)), worst


@lru_cache(maxsize=1)
def table():
    """The stored table: a dictionary with photons and muons (particle, energy, bin) and events (particle, energy)."""
    with np.load(TABLE) as stored:
        return {name: stored[name] for name in stored.files}


# --- The photons of a hot hole ---
WIDTH = np.log(EDGES[1]/EDGES[0])
MIDDLE = np.sqrt(EDGES[1:]*EDGES[:-1])                     # energies at which hot_photons gives its results
JETS = ("down", "up", "strange", "charm", "bottom", "top", "gluon")


def emitted(name, M, E):
    """Particles of evaporation.PARTICLES per second per GeV, all spin states. W, Z and the gluon are solved with their mass, (6036)."""
    from . import proca
    from .evaporation import PARTICLES
    from .physical import HBAR, HBAR_C, emission_rate, radius
    from .sums import occupation
    spin, states, m = PARTICLES[name]
    if spin != 1 or m == 0:
        return states*emission_rate(spin, M, E, m)
    scale, E, kinds = radius(M)/HBAR_C, np.asarray(E, float), (0, 1) if name == "gluon" else (0, 1, 2)     # the gluon has only two directions of spin
    mu = scale*m
    x = np.maximum(scale*E, mu*(1 + 1e-7))                 # Gamma hardly changes in the last ten-millionth above the threshold
    total, active, ell = np.zeros(len(x)), E > m, int(len(kinds) == 2)
    while active.any():
        term = sum((2*ell + 1)*proca.transmission(kind, x[active], mu, ell) for kind in kinds if kind == 2 or ell > 0)
        total[active] += term
        active[active] = (term > 1e-10*total[active]) | (ell <= 3*x[active] + 2)
        ell += 1
    return states/len(kinds)*occupation(1, x)*total/(2*np.pi*HBAR)


@lru_cache(maxsize=None)
def _weights(name, M, low, high, step):
    """W of (5939) by spline and by straight lines, and the energies below the table with their weights."""
    from scipy.interpolate import CubicSpline

    from .evaporation import PARTICLES
    from .physical import temperature
    stored, i, m, kT = table(), list(CODES).index(name), PARTICLES[name][2], temperature(M)
    j = np.flatnonzero(stored["events"][i])[::step]
    grid, none = stored["energies"][j], np.zeros(0)
    first, last = max(m, low), min(m + 44*kT, high, grid[-1])
    if last <= first or m > 45*kT:                         # too heavy to be emitted
        return j, np.zeros(len(j)), np.zeros(len(j)), none, none
    inner = np.concatenate([grid, m + kT*np.array([0.01, 0.1, 0.5, 1, 2, 4, 7, 11, 16, 22, 30])])
    edge = np.unique(np.concatenate([[first, last], inner[(inner > first) & (inner < last)]]))
    t, w = np.polynomial.legendre.leggauss(12)
    half = np.diff(edge)[:, None]/2
    E, weight = (edge[:-1, None] + half*(t + 1)).ravel(), (half*w).ravel()
    weight = weight*emitted(name, M, E)
    inside = E >= grid[0]
    x, w = np.log(E[inside]), weight[inside]
    spline = w @ CubicSpline(np.log(grid), np.eye(len(j)))(x)
    lines = np.array([w @ np.interp(x, np.log(grid), row) for row in np.eye(len(j))])
    return j, spline, lines, E[~inside], weight[~inside]


def fold(name, M, what="photons", low=0.0, high=1e99, step=1):
    """(5939): photons (or muons) per second and per unit of ln E in each bin, and the square of the statistical error.

    Only particles with energies between low and high count. step=2 takes every second energy of the table, for tests.
    """
    j, spline, lines, below, weight = _weights(name, float(M), low, high, step)
    i = list(CODES).index(name)
    counts, pairs, grid = table()[what][i, j], table()["events"][i, j], table()["energies"][j]
    unit = 2*pairs[:, None]*WIDTH
    shape, extra = counts/unit, np.zeros(len(MIDDLE))
    if len(below):                                         # below the table: the same shape in (photon energy)/E
        sums, bins = np.concatenate([[0], np.cumsum(shape[0])]), np.log(EDGES)
        for e, part in zip(below, weight):
            extra += part*np.diff(np.interp(bins - np.log(e/grid[0]), bins, sums))
    first = np.zeros(len(j))
    first[0] = weight.sum()
    total, square = spline @ shape + extra, (spline + first)**2 @ (counts/unit**2)
    simple = lines @ shape + extra                         # far in the tail the spline swings around zero: use straight lines there
    return np.where(total > 3*np.sqrt(square), total, simple), square


@lru_cache(maxsize=1)
def _muon_matrix():
    """Photons per unit of ln E in each bin (columns) from one muon with the energy of each bin (rows), as in (5932)."""
    from .decays import MUON, MUON_END, _gauss, muon_at_rest
    matrix = np.zeros((len(MIDDLE), len(MIDDLE)))
    for row, E in enumerate(MIDDLE):
        if E > MUON*1.0001:
            eta, low = np.arccosh(E/MUON), np.log(MIDDLE)
            high = np.minimum(low + eta, np.log(MUON_END))
            t, w = _gauss(np.minimum(low - eta, high), high, 12, 0.5)
            matrix[row] = MIDDLE*(w*muon_at_rest(np.exp(t))).sum(1)/(2*np.sinh(eta))
    return matrix


def lost_share(M):
    """Share of the power in light quarks that they carry above the last energy of the table (1000 GeV). Their photons are missing."""
    from .physical import temperature
    from .sums import power
    if ENERGIES[-1] > 45*temperature(M):                   # less than e^-45; the waves themselves can't be solved so far out
        return 0.0
    return float(power(0.5, 0.0, ENERGIES[-1]/temperature(M)/(4*np.pi))/power(0.5))


def jet_photons(M, names=JETS, high=1e99):
    """Photons per second per GeV at MIDDLE from these particles, from the muons in their jets, and the square of the statistical error.

    The table ends at 1000 GeV. A warning appears when particles above that carry more than 0.1% of the power, from about kT = 75 GeV on.
    """
    lost = lost_share(M) if high > ENERGIES[-1] else 0.0
    if not lost <= 1e-3:
        warnings.warn(f"this hole is too hot for the table: {100*lost:.1f}% of the power in quarks is above 1000 GeV, and its photons are missing",
                      stacklevel=2)
    photons, square, muons = np.zeros(len(MIDDLE)), np.zeros(len(MIDDLE)), np.zeros(len(MIDDLE))
    for name in names:
        part, error = fold(name, M, high=high)
        photons, square = photons + part, square + error
        muons += fold(name, M, "muons", high=high)[0]
    return photons/MIDDLE, (muons*WIDTH @ _muon_matrix())/MIDDLE, square/MIDDLE**2


def hot_photons(M):
    """All photons of a hole with quarks and gluons, per second per GeV at the energies MIDDLE: (dictionary of sources, statistical error).

    Not for holes hotter than about kT = 75 GeV: photons are missing there, almost all of them at 1000 GeV. See `jet_photons` for the warning.
    """
    from . import decays
    jets, muons, square = jet_photons(M)
    heavy, more, error = jet_photons(M, ("tau", "W", "Z", "Higgs"), ENERGIES[-1])     # the end of the table: no second warning
    return {"direct": decays.direct_photons(M, MIDDLE), "quarks and gluons": jets, "tau, W, Z, Higgs": heavy,
            "decay of muons": muons + more + decays.decay_photons("muon", M, MIDDLE, decays.muon_at_rest, decays.MUON_END),
            "creation of e and mu": decays.charge_photons("electron", M, MIDDLE) + decays.charge_photons("muon", M, MIDDLE)}, np.sqrt(square + error)
