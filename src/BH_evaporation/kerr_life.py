"""The life of rotating holes that emit particles with mass.

The losses f and g of (5897) are read from data/kerr_mass_losses.csv, for 0.001 <= a_* <= 0.99 and z = mc^2/kT_0 <= 45,
and interpolated in ln f and ln g. T_0 is the temperature of a hole of the same mass without rotation.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from . import kerr
from .evaporation import COOL_PARTICLES, PARTICLES, RATE
from .physical import temperature

TABLE = Path(__file__).parent / "data" / "kerr_mass_losses.csv"
FIRST, LAST, Z_MAX = 0.001, 0.99, 45.0


def grid(masses, turns):
    """Points in z (closer together for light particles) and Chebyshev points in arcsin(a_*), both ends included."""
    low, high = np.arcsin(FIRST), np.arcsin(LAST)
    spin_a = np.sin(low + (high - low)*(1 - np.cos(np.pi*np.arange(turns)/(turns - 1)))/2)
    spin_a[0], spin_a[-1] = FIRST, LAST
    return Z_MAX*np.linspace(0, 1, masses)**1.5, spin_a


def cut_losses(s, z, spin_a, nodes=10):
    """(f, g) with BlackHawk 3.0's shortcut (5898), for all masses z (increasing) at once: shape (len(z), 2)."""
    mu = np.asarray(z)/(4*np.pi)
    t, w = np.polynomial.legendre.leggauss(nodes)
    low, top, pieces, limits = 0.0, max(mu[-1] + 0.5, 4*kerr.rotation(spin_a)), [], []
    while True:
        edge = np.unique(np.concatenate([kerr._panels(s, spin_a, low, top), mu[(mu > low) & (mu < top)]]))
        half = np.diff(edge)/2
        x = edge[:-1, None] + half[:, None]*(t + 1)
        Q, J = kerr.wave_sum(s, x.ravel(), spin_a, small=1e-9)
        pieces.append(np.stack([(half[:, None]*w*x*Q.reshape(x.shape)).sum(1), (half[:, None]*w*J.reshape(x.shape)).sum(1)], 1))
        limits.append(edge[:-1])
        beyond = np.concatenate(pieces)[np.concatenate(limits) >= mu[-1] - 1e-12].sum(0)
        if low and pieces[-1][:, 0].sum() < 1e-6*beyond[0]:
            break
        low, top = top, top + 1.0
    pieces, limits = np.concatenate(pieces), np.concatenate(limits)
    above = np.array([pieces[limits >= v - 1e-12].sum(0) for v in mu])
    return above/[8*np.pi, 4*np.pi*spin_a]


@lru_cache(maxsize=None)
def _curves(rule, s):
    """ln f and ln g as cubic splines in z^(2/3); each value holds the Chebyshev coefficients in arcsin(a_*)."""
    with TABLE.open(newline="", encoding="utf-8") as file:
        rows = np.array([[float(r[k]) for k in ("z", "spin_a", "f", "g")] for r in csv.DictReader(file)
                         if r["rule"] == rule and float(r["spin"]) == s])
    if len(rows) == 0:
        raise ValueError(f'no table for spin {s} with rule "{rule}"')
    z, spin_a = np.unique(rows[:, 0]), np.unique(rows[:, 1])
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    values = np.log(rows[order, 2:]).reshape(len(z), len(spin_a), 2)
    A = np.linalg.inv(np.polynomial.chebyshev.chebvander(_place(spin_a), len(spin_a) - 1))
    return CubicSpline((z/Z_MAX)**(2/3), np.einsum("ja,zak->zjk", A, values))


def _place(spin_a):
    low, high = np.arcsin(FIRST), np.arcsin(LAST)
    return np.clip(2*(np.arcsin(np.clip(spin_a, FIRST, LAST)) - low)/(high - low) - 1, -1, 1)


def state_losses(s, z, spin_a, rule="exact"):
    """(f, g) of one spin state for an array z and one a_*: shape (2, len(z)). Zero for z > 45."""
    z = np.atleast_1d(np.asarray(z, float))
    c = _curves(rule, s)((np.minimum(z, Z_MAX)/Z_MAX)**(2/3))
    A = np.polynomial.chebyshev.chebvander(_place(spin_a), c.shape[1] - 1).ravel()
    return np.where(z < Z_MAX, np.exp(np.einsum("zjk,j->kz", c, A)), 0.0)


def total_losses(M, spin_a, rule="all", particles=PARTICLES):
    """(f, g) of all particles for one hole of M kilograms.

    rule : "all"   solves every particle with its mass, (6011). The others are for comparisons:
           "full"  uses the shortcut (5898) for the gluon: massless waves, cut off at E = m c^2
           "exact" uses it for W and Z too
           "cut"   uses it for every particle, as BlackHawk 3.0 does
    """
    if rule == "all":                                      # every particle solved with its mass, (6011)
        from . import gluon
        rest = {name: v for name, v in particles.items() if name != "gluon"}
        found = total_losses(M, spin_a, "full", rest)
        return found + gluon.rotating_losses(gluon.MASS/temperature(M), spin_a) if "gluon" in particles else found
    if rule not in ("cut", "exact", "full"):
        raise ValueError('rule must be "cut", "exact", "full" or "all"')
    kT, total, groups = temperature(M), np.zeros(2), {}
    for name, (s, n, m) in particles.items():
        solved = rule != "cut" and (s < 1 or (rule == "full" and name in ("W", "Z")))
        groups.setdefault((s, "exact" if solved else "cut"), []).append((n, m/kT))
    for (s, how), group in groups.items():
        n, z = np.array(group).T
        total += state_losses(s, z, spin_a, how) @ n
    return total


def particles_of(M, switch=0.2):
    """Quarks and gluons for kT_0 > switch (GeV), pions instead below it, as in (5852)."""
    return PARTICLES if temperature(M) > switch else COOL_PARTICLES


def life(M, spin_a, rule="all", particles=None, end=1e-4, points=400):
    """Follow (5900) from M kilograms and a_* = spin_a down to the mass end*M.

    Returns arrays (mass, a_*, time in seconds). The time that is left at the end is about end^3 of the whole.
    """
    if not 0 < spin_a <= LAST:
        raise ValueError("need 0 < spin_a <= 0.99")

    def slope(q, y, now):                                  # q = ln(M_first/M), y = ln a_* and the time in units of M^3/RATE
        mass = M*np.exp(-q)
        f, g = total_losses(mass, np.exp(y[0]), rule, now)
        return [-(g/f - 2), np.exp(-3*q)/f]

    marks = [0.0, -np.log(end)]
    if particles is None:                                  # the list changes at kT_0 = 0.2 GeV: stop and start again there
        change = np.log(0.2/temperature(M))
        if 0 < change < marks[1]:
            marks.insert(1, change)
    out, y = [], [np.log(spin_a), 0.0]
    for low, high in zip(marks, marks[1:]):
        now = particles or particles_of(M*np.exp(-(low + high)/2))
        q = np.linspace(low, high, points)
        r = solve_ivp(slope, (low, high), y, t_eval=q, args=(now,), rtol=1e-8, atol=1e-10, method="DOP853")
        out.append(np.vstack([q, r.y]))
        y = r.y[:, -1]
    q, turn, time = np.hstack(out)
    return M*np.exp(-q), np.exp(turn), time*M**3/RATE
