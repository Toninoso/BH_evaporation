"""Make the stored tables and test values again:   python tools/make_tables.py [name ...]

Names: kerr_losses, kerr_mass_losses, reference_kerr_scalar, reference_kerr_spinor, gluon_losses. Without a name: all of them.
kerr_mass_losses needs the longest, about 10 to 20 minutes on four to eight cores.
The other reference_*.csv files hold random waves solved with the precise solvers and are not made here.
"""
import csv
import sys
import time

import numpy as np

from BH_evaporation import gluon, kerr, kerr_life, kerr_mass, kerr_precise, kerr_proca

DATA = kerr_life.TABLE.parent


def write(name, header, rows):
    with (DATA / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows([[v if isinstance(v, str) else repr(v.item() if hasattr(v, "item") else v) for v in row] for row in rows])


def kerr_losses():
    """f and g without mass, at 14 rotations."""
    spin_a = np.sin(np.arcsin(0.9999)*(1 - np.cos(np.pi*np.arange(14)/13))/2)
    spin_a[0], spin_a[-1] = 0.001, 0.9999                  # g needs a little rotation
    write("kerr_losses", ("spin", "spin_a", "f", "g"), [(float(s), v, *map(float, kerr.losses(s, v))) for s in (0, 0.5, 1, 2) for v in spin_a])


def kerr_mass_losses(masses=21, turns=9):
    """f and g with mass, for the shortcut ("cut") and the solved waves ("exact")."""
    z_grid, spin_grid = kerr_life.grid(masses, turns)
    rows, clock = [], time.perf_counter()
    for v in spin_grid:
        cut = {s: kerr_life.cut_losses(s, z_grid, v) for s in (0, 0.5, 1, 2)}
        rows += [("cut", s, z, v, *map(float, pair)) for s in cut for z, pair in zip(z_grid, cut[s])]
        exact = {}
        for s in (0, 0.5, 1):
            exact[s] = np.zeros_like(cut[s])
            for i, z in enumerate(z_grid):
                if s == 1 and z == 0:                      # two waves of spin 1 and one of spin 0
                    exact[s][i] = (2*cut[1][0] + exact[0][0])/3
                elif cut[s][i, 0] < 1e-8*cut[s][0, 0]:     # far too weak to matter: only continue the curve
                    exact[s][i] = cut[s][i]*exact[s][i - 1]/cut[s][i - 1]
                elif s == 1:
                    exact[s][i] = kerr_proca.losses(z/(4*np.pi), v, quick=True)
                else:
                    exact[s][i] = kerr_mass.losses(s, z/(4*np.pi), v, quick=True)
        rows += [("exact", s, z, v, *map(float, pair)) for s in exact for z, pair in zip(z_grid, exact[s])]
        print(f"  a_* = {v:.3f}: {time.perf_counter() - clock:.0f} s so far", flush=True)
    write("kerr_mass_losses", ("rule", "spin", "z", "spin_a", "f", "g"), rows)
    kerr_life._curves.cache_clear()


def reference_kerr_scalar():
    """42 waves of spin 0 with mass and rotation, precise solver."""
    rng, rows = np.random.default_rng(11), []
    for v, count in ((0.3, 12), (0.9, 12), (0.99, 12), (0.9999, 6)):
        for _ in range(count):
            ell, x = int(rng.integers(0, 6)), float(10**rng.uniform(-1.5, 0.7))
            m, mu = int(rng.integers(0, 2*ell + 1)) - ell, x*float(rng.uniform(0.2, 0.98))
            rows.append((x, mu, v, ell, m, float(kerr_precise.transmission(0, x, v, ell, m, mu=mu))))
    write("reference_kerr_scalar", ("x", "mu", "spin_a", "ell", "m", "Gamma"), rows)


def reference_kerr_spinor():
    """40 waves of spin 1/2 with mass and rotation, precise solver."""
    rng, rows = np.random.default_rng(12), []
    for v in (0.3, 0.9, 0.99, 0.9999):
        for _ in range(10):
            j, x = int(rng.integers(0, 5)) + 0.5, float(10**rng.uniform(-1.5, 0.7))
            m, mu, sign = int(rng.integers(0, 2*j + 1)) - j, x*float(rng.uniform(0.2, 0.95)), int(rng.choice([-1, 1]))
            rows.append((x, mu, v, j, m, sign, float(kerr_precise.spinor(x, mu, v, j, m, sign))))
    write("reference_kerr_spinor", ("x", "mu", "spin_a", "j", "m", "sign", "Gamma"), rows)


def gluon_losses():
    gluon.make_table()


if __name__ == "__main__":
    jobs = {f.__name__: f for f in (kerr_losses, kerr_mass_losses, reference_kerr_scalar, reference_kerr_spinor, gluon_losses)}
    for name in sys.argv[1:] or jobs:
        start = time.perf_counter()
        jobs[name]()
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
