"""The gluon with an effective mass, solved instead of BlackHawk's shortcut.

states = 2: the two transverse waves (kinds 0 and 1 of proca.py) and 8 colours, 16 states. For kT far above the mass this is the massless gluon.
states = 3: all three waves of a particle with mass and spin 1, 24 states. For comparison only.
Units: z = m c^2/kT_0, where T_0 belongs to a hole of the same mass without rotation; mu = z/(4 pi).
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import BarycentricInterpolator, CubicSpline

from . import kerr, kerr_life, kerr_proca, proca

TABLE = Path(__file__).parent / "data" / "gluon_losses.csv"
COLOURS, MASS, Z_MAX = 8, 0.2, 45.0                        # MASS in GeV, the value of BlackHawk


# --- Holes at rest -------------------------------------------------------------
@lru_cache(maxsize=None)
def _curve(nodes=90):
    z = Z_MAX*(1 + np.cos(np.pi*np.arange(nodes)/(nodes - 1)))/2
    return BarycentricInterpolator(z, np.log([proca.powers(max(v, 1e-4)/(4*np.pi))[:2].sum() for v in z]))


def power(z, states=2):
    """Loss of mass f of all gluons together, for a hole at rest."""
    z = np.asarray(z, float)
    if states == 3:
        return 3*COLOURS*proca.state_power(z)
    return np.where(z < Z_MAX, 3*COLOURS*np.exp(_curve()(np.minimum(z, Z_MAX))), 0.0)


# --- Rotating holes ------------------------------------------------------------
def wave_sum(x, mu, spin_a, small=1e-9):
    """(Q, J) of (6010): the sum over both transverse waves."""
    x = np.atleast_1d(np.asarray(x, float))
    heat, turn = kerr.temperature(spin_a), kerr.rotation(spin_a)
    peak, reach = x*min(3, 1/max(turn, 1e-9)), 10 - np.log(small)
    Q, J, active, ell = np.zeros(len(x)), np.zeros(len(x)), np.arange(len(x)), 1
    while len(active):
        m = np.arange(2*ell + 1.0) - ell
        y = (x[active] - m[:, None]*turn)/heat
        row, column = np.nonzero(y < np.maximum(y.min(0), 0) + reach)          # the others are too weak to matter
        gamma = kerr_proca.transmission(np.array([[0], [1]]), x[active][column], mu, spin_a, ell, m[row])
        failed = np.isnan(gamma)
        if (failed & (y[row, column] < 10)).any():
            raise ArithmeticError(f"a wave gave no result: ell = {ell}, mu = {mu!r}, a_* = {spin_a!r}")
        gamma[failed] = 1.0                                # Gamma is almost 1 there, and the thermal factor below e^-10
        part = gamma.sum(0)/np.expm1(np.minimum(y[row, column], 700))
        term, twist = np.zeros(len(active)), np.zeros(len(active))
        np.add.at(term, column, part)
        np.add.at(twist, column, m[row]*part)
        Q[active] += term
        J[active] += twist
        active = active[~((abs(term) <= small*abs(Q[active])) & (ell > peak[active] + 2))]
        ell += 1
    return Q, J


def losses(mu, spin_a, nodes=6, small=1e-6):
    """(f, g) of one of the 16 states."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    v, w3 = np.polynomial.legendre.leggauss(4*nodes)
    v, total = (v + 1)/2, np.zeros(2)
    low, top = mu, max(mu + 1.0, 2.0, 4*kerr.rotation(spin_a))
    while True:
        limits = kerr._panels(1, spin_a, low, top)
        half = np.diff(limits)/2
        x, weight = (limits[:-1, None] + half[:, None]*(t + 1)).ravel(), (half[:, None]*w).ravel()
        if low == mu:                                      # more points near the threshold, (5845)
            x = np.concatenate([low + 2*half[0]*v**3, x[nodes:]])
            weight = np.concatenate([half[0]*w3*3*v**2, weight[nodes:]])
        x = np.maximum(x, mu*(1 + 1e-7))
        Q, J = wave_sum(x, mu, spin_a, small/100)
        more = np.array([np.sum(weight*x*Q), np.sum(weight*J)])
        total += more
        if low > mu and abs(more[0]) <= small*abs(total[0]):
            return total[0]/(16*np.pi), total[1]/(8*np.pi*spin_a) if spin_a else np.nan
        low, top = top, top + 0.7


def make_table(masses=14, turns=9):
    """Write data/gluon_losses.csv: f and g of one of the 16 states. Most masses are small ones: there the gluon matters."""
    z, spin_a = Z_MAX*np.linspace(0, 1, masses)**2.5, kerr_life.grid(3, turns)[1]
    rows = [(v, a, *(kerr.losses(1, a) if v == 0 else losses(v/(4*np.pi), a))) for a in spin_a for v in z]
    with TABLE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("z", "spin_a", "f", "g"))
        writer.writerows([[repr(float(v)) for v in row] for row in rows])
    _curves.cache_clear()
    return len(rows)


@lru_cache(maxsize=None)
def _curves():
    with TABLE.open(newline="", encoding="utf-8") as file:
        rows = np.array([[float(r[k]) for k in ("z", "spin_a", "f", "g")] for r in csv.DictReader(file)])
    z, spin_a = np.unique(rows[:, 0]), np.unique(rows[:, 1])
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    values = np.log(rows[order, 2:]).reshape(len(z), len(spin_a), 2)
    A = np.linalg.inv(np.polynomial.chebyshev.chebvander(kerr_life._place(spin_a), len(spin_a) - 1))
    return CubicSpline((z/Z_MAX)**(2/3), np.einsum("ja,zak->zjk", A, values))


def rotating_losses(z, spin_a, states=2):
    """(f, g) of all gluons together, from the table: 0.001 <= a_* <= 0.99."""
    if states == 3:
        return 3*COLOURS*kerr_life.state_losses(1, z, spin_a, "exact")[:, 0]
    if z >= Z_MAX:
        return np.zeros(2)
    A = np.polynomial.chebyshev.chebvander(kerr_life._place(spin_a), 8).ravel()
    return 2*COLOURS*np.exp(A@_curves()((z/Z_MAX)**(2/3)))
