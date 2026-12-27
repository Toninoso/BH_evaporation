"""Compare both solvers with the stored values.

Run with   python -m BH_evaporation.selftest   (about two to five minutes).
"""
import csv
import time
from pathlib import Path

import numpy as np
from flint import arb, ctx

from . import (decays, evaporation, fast, hadrons, kerr, kerr_life, kerr_mass, kerr_precise, kerr_proca, kerr_proca_precise, native, precise,
               proca, proca_precise)
from .physical import temperature, totals
from .sums import power

DATA = Path(__file__).parent / "data"
LIMIT_FAST, LIMIT_PRECISE = 1e-8, 1e-17


def _read(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def _worst(errors):
    """The largest error. Unlike max() of Python, a nan among them always gives nan, and then the check fails."""
    return float(np.max([float(e) for e in errors]))


def _fast_error(rows):
    worst = 0.0
    for spin in sorted({float(r.get("spin", 0)) for r in rows}):
        part = [r for r in rows if float(r.get("spin", 0)) == spin]
        x, mu, ell, sign = (np.array([float(r.get(k, 1)) for r in part])
                            for k in ("x", "mu", "ell", "sign"))
        exact = np.array([float(r["Gamma"]) for r in part])
        got = fast.transmission(spin, x, mu, ell, sign.astype(int), fallback=False).Gamma
        worst = _worst([worst, np.max(abs(got/exact - 1))])
    return worst


def _native_error(rows):
    spin, x, mu, ell, sign, exact = (np.array([float(r[k]) for r in rows])
                                     for k in ("spin", "x", "mu", "ell", "sign", "Gamma"))
    return float(np.max(abs(native.transmission(spin, x, mu, ell, sign, fallback=False).Gamma/exact - 1)))


def _integral_error():
    """60 against 100 points for a light pion, where the threshold is hardest to integrate."""
    a, b = (np.array(totals(0, 1e10, 0.1349768, nodes)) for nodes in (60, 100))
    return float(np.max(abs(a/b - 1)))


def _curve_error():
    """The curves p_s(z) of evaporation.py against direct integration."""
    return _worst(abs(float(evaporation.state_power(s, z))/(power(s, z/(4*np.pi))/4) - 1)
               for s in (0, 0.5) for z in (0.7, 3.3, 11.0, 29.0))


def _lifetime_error():
    """The lifetime integral for a constant alpha, where it is M^3/(3 alpha)."""
    M, tau = evaporation.lifetimes(lambda M: np.full_like(M, 2e-4), 1e12)
    return abs(float(tau[-1])*3*2e-4*evaporation.RATE/(M[-1]**3 - M[0]**3) - 1)


def _kerr_errors(rows):
    """Rotating holes: the fast solver, and every 12th wave with the precise one."""
    names = ("spin", "x", "spin_a", "ell", "m")
    exact = np.array([float(r["Gamma"]) for r in rows])
    got = kerr.transmission(*(np.array([float(r[k]) for r in rows]) for k in names))
    again = [float(kerr_precise.transmission(*(float(r[k]) for k in names))) for r in rows[::12]]
    return float(np.max(abs(got/exact - 1))), float(np.max(abs(np.array(again)/exact[::12] - 1)))


def _mass_errors(name, solver, exact_solver, names, step):
    """Mass and rotation together: the fast solver, and every `step`-th wave with the precise one."""
    rows = _read(name)
    exact = np.array([float(r["Gamma"]) for r in rows])
    got = solver(*(np.array([float(r[k]) for r in rows]) for k in names))
    again = [float(exact_solver({k: float(r[k]) for k in names})) for r in rows[::step]]
    return float(np.max(abs(got/exact - 1))), float(np.max(abs(np.array(again)/exact[::step] - 1)))


def _table_error():
    """Stored losses with mass against slower, more accurate sums, for a light and a heavy particle."""
    rows = [r for r in _read("kerr_mass_losses.csv") if r["rule"] == "exact"]
    turn = sorted({float(r["spin_a"]) for r in rows}, key=lambda v: abs(v - 0.5))[0]
    worst = 0.0
    for s in (0, 0.5):
        part = [r for r in rows if float(r["spin"]) == s and float(r["spin_a"]) == turn]
        for want in (1, 8):
            r = min(part, key=lambda r: abs(float(r["z"]) - want))
            new = kerr_mass.losses(s, float(r["z"])/(4*np.pi), turn)
            worst = _worst([worst, abs(new[0]/float(r["f"]) - 1), abs(new[1]/float(r["g"]) - 1)])
    return worst


def _life_error():
    """Lives without rotation from the table against evaporation.py."""
    return _worst(abs(kerr_life.life(M, 0.001, rule)[2][-1]
                   / evaporation.lifetimes(lambda q: evaporation.alpha_realistic(q, name), M)[1][-1] - 1)
               for M in (5e11, 1e10) for rule, name in (("exact", "exact"), ("cut", "v3")))


def _proca_errors(name, solver, exact_solver, names, step):
    """Spin 1 with mass: the fast solver, and every `step`-th wave with the precise one."""
    rows = [[int(r["kind"])] + [float(r[k]) for k in names] + [float(r["Gamma"])] for r in _read(name)]
    exact = np.array([r[-1] for r in rows])
    got = solver(*np.array(rows)[:, :-1].T)
    again = np.array([float(exact_solver(*r[:-1])) for r in rows[::step]])
    return float(np.max(abs(got/exact - 1))), float(np.max(abs(again/exact[::step] - 1)))


def _amplification_error():
    """Largest amplification for ell = m = 1 at a_* = 0.99 against arXiv:2607.18395 (printed there with one decimal), in %."""
    worst = 0.0
    for half, even, odd in ((0.1, 4.4, 3.7), (0.25, 5.7, 2.1), (0.4, 6.4, 0.5)):
        x = np.linspace(2*half*1.0001, kerr.rotation(0.99)*0.9999, 600)
        for kind, known in ((1, even), (0, odd)):
            worst = _worst([worst, abs(-100*kerr_proca.transmission(kind, x, 2*half, 0.99, 1, 1).min() - known)])
    return worst


def _proca_table_error():
    """Stored losses of W and Z against slower, more accurate sums, for a light and a heavy particle."""
    rows = [r for r in _read("kerr_mass_losses.csv") if r["rule"] == "exact" and float(r["spin"]) == 1 and float(r["z"]) > 0]
    turn = sorted({float(r["spin_a"]) for r in rows}, key=lambda v: abs(v - 0.5))[0]
    worst = 0.0
    for want in (1, 8):
        r = min((r for r in rows if float(r["spin_a"]) == turn), key=lambda r: abs(float(r["z"]) - want))
        new = kerr_proca.losses(float(r["z"])/(4*np.pi), turn)
        worst = _worst([worst, abs(new[0]/float(r["f"]) - 1), abs(new[1]/float(r["g"]) - 1)])
    return worst


def _full_life_error():
    """Lives without rotation, W, Z and the gluon included, from the tables against evaporation.py."""
    return _worst(abs(kerr_life.life(M, 0.001, rule)[2][-1]
                   / evaporation.lifetimes(lambda q: evaporation.alpha_realistic(q, rule), M)[1][-1] - 1)
               for M in (1e9, 1e7) for rule in ("full", "all"))


def _photon_errors():
    """Photons: (name, error, limit) for each check."""
    from scipy.special import k0
    m, M = decays.PION, temperature(1.0)/0.05              # a hole with kT = 50 MeV
    top = decays.two_photons(m/2, lambda e: np.exp(-e/0.1), m, m + 4.4)[0]
    t, w = np.polynomial.legendre.leggauss(200)
    last = np.arccosh(1 + 44*0.05/m)
    eta = last*(t + 1)/2
    rate = decays.pion_photons(M, m/2*np.exp(eta))
    number = np.sum(w*last/2*rate*m*np.cosh(eta))
    soft = 1e-9*decays.muon_at_rest(1e-9)/(decays.ALPHA/np.pi*(np.log(1/decays.R) - 17/6))
    known = ((0.5, 0.1, 0.05, decays.ELECTRON, 2.599602e-1), (0.5, 0.3, 0.1, decays.MUON, 1.681433e-2),
             (0, 0.5, 0.2, decays.CHARGED_PION, 7.460886e-3))      # from Dirac matrices
    charge = _worst(abs(decays.sudden_charge(s, E, w, mass)/v - 1) for s, E, w, mass, v in known)
    stored, worst, hot = hadrons.table(), 0.0, temperature(1.0)/3.0
    for name in ("up", "gluon"):                           # energy of the photons against PYTHIA's share
        i, mass = list(hadrons.CODES).index(name), evaporation.PARTICLES[name][2]
        x, w = decays._gauss(np.log([mass*(1 + 1e-9)]), np.log([mass + 132.0]), 16, 0.1)
        E = np.exp(x[0])
        want = np.sum(w[0]*E*E*hadrons.emitted(name, hot, E)*np.interp(x[0], np.log(stored["energies"]), stored["in_photons"][i]))
        worst = _worst([worst, abs(np.sum(hadrons.WIDTH*hadrons.MIDDLE*hadrons.fold(name, hot)[0])/want - 1)])
    checks = [("photons, exact maximum", abs(top/(2*k0(m/0.1)) - 1), 1e-10),
              ("photons, two for each pion", abs(number/totals(0, M, m)[0]/2 - 1), 1e-8),
              ("photons, soft limit of the muon", abs(soft - 1), 1e-6),
              ("photons, sudden charges", charge, 1e-6),
              ("photons, energy of the jets", worst, 5e-3)]
    # Z decays into quarks at LEP: 20.97 +- 1.15 photons; here with the table, where kaons decay too, so only roughly
    i, j = [list(hadrons.CODES).index(q) for q in ("up", "down")], int(np.argmin(abs(hadrons.ENERGIES - 45.6)))
    per_pair = np.mean(stored["photons"][i, j].sum(1)/stored["events"][i, j])
    checks.append(("photons, table against LEP", abs(per_pair/20.97 - 1), 0.25))
    try:
        got = hadrons.simulate((2, float(hadrons.ENERGIES[j]), 3000, 99))
        checks.append(("photons, new PYTHIA events", abs(got[0].sum()/got[2]/(stored["photons"][i[0], j].sum()/stored["events"][i[0], j]) - 1), 0.05))
    except ImportError:
        print("  skip  new PYTHIA events: pythia8mc is not installed")
    return checks


def _missing_errors():
    """Spin 3/2, spin 2 with mass, charge and the gluon: (name, error, limit) for each check. Every 12th wave again with the precise solvers."""
    from . import (charge, charge_precise, gluon, gravitino, gravitino_precise, kerr_gravitino, kerr_gravitino_precise, kerr_massive_graviton,
                   kerr_massive_graviton_precise)

    def table(name):
        rows = [{k: float(v) for k, v in r.items()} for r in _read(name)]
        return rows, np.array([r.pop("Gamma") for r in rows])

    def worst(got, exact):
        return float(np.max(abs(np.array(got, float)/exact - 1)))
    out = []
    rows, exact = table("reference_spin_3_2.csv")
    out.append(("spin 3/2, no mass", worst(kerr.transmission(*np.array([list(r.values()) for r in rows]).T), exact), LIMIT_FAST))
    out.append(("spin 3/2, no mass, precise", worst([kerr_precise.transmission(*r.values()) for r in rows[::12]], exact[::12]), 1e-13))
    rows, exact = table("reference_gravitino.csv")
    out.append(("spin 3/2, mass, at rest", worst(gravitino.transmission(*np.array([list(r.values()) for r in rows]).T), exact), LIMIT_FAST))
    out.append(("spin 3/2, mass, precise", worst([gravitino_precise.transmission(int(r["kind"]), r["x"], r["mu"], r["j"], int(r["sign"]))
                                                  for r in rows[::12]], exact[::12]), 1e-13))
    for title, file, quick, slow in (("spin 3/2, mass, rotating", "reference_kerr_gravitino.csv", kerr_gravitino, kerr_gravitino_precise),
                                     ("spin 2, mass, rotating", "reference_kerr_massive_graviton.csv", kerr_massive_graviton, kerr_massive_graviton_precise)):
        rows, exact = table(file)
        got, again = [], []
        for n, r in enumerate(rows):
            x, mu, spin_a, m, k = *list(r.values())[:4], int(r["number"])
            gamma, u, nu = (v[0, k] for v in quick.transmission(x, mu, spin_a, m, k + 1))
            got.append(gamma)
            if n % 12 == 0:
                again.append(slow.transmission(x, mu, spin_a, m, u, nu))
        out += [(title, worst(got, exact), LIMIT_FAST), (title + ", precise", worst(again, exact[::12]), 1e-8)]
    rows, exact = table("reference_charge.csv")
    got, again = [], []
    for n, r in enumerate(rows):
        half = r.pop("spin") == 0.5
        if not half:
            r.pop("sign")
        got.append((charge.spinor if half else charge.scalar)(*r.values()))
        if n % 4 == 0:
            r = {k: int(v) if k == "sign" or (k == "m" and not half) else v for k, v in r.items()}
            again.append((charge_precise.spinor if half else charge_precise.scalar)(*r.values()))
    out += [("electric charge", worst(got, exact), LIMIT_FAST), ("electric charge, precise", worst(again, exact[::4]), 1e-13)]
    Z, chance, _ = charge.balance([(0.5, 2, 2.0, 3)])
    out.append(("charge of the hole, published 2.42", abs(np.sqrt(chance@Z**2)/2.42 - 1), 5e-3))
    direct = 16*np.array(gluon.losses(0.9/(4*np.pi), 0.8))
    out.append(("gluon, stored losses", float(np.max(abs(gluon.rotating_losses(0.9, 0.8)/direct - 1))), 2e-3))
    return out


def _charged_w_errors():
    """The W with charge: (name, error, limit) for each check."""
    from . import charge, charged_w, charged_w_precise
    rows = [{k: float(v) for k, v in r.items()} for r in _read("reference_charged_w.csv")]
    exact = np.array([r.pop("Gamma") for r in rows])
    fast = charged_w.transmission(*np.array([list(r.values()) for r in rows]).T)
    again = [float(charged_w_precise.transmission(int(r["part"]), r["x"], r["mu"], int(r["ell"]), r["q"])) for r in rows[::6]]
    light = charged_w.light(0.4, 0, 1, 0, 0.05)            # (6028) for a very small mass
    pair = charged_w.transmission(1, 0.4, 0.001, 1, 0.05) - charge.scalar(0.4, 0.001, 0, 1, 0, 0.05)
    stored = [{k: float(v) for k, v in r.items()} for r in _read("charged_w_emission.csv")][0]
    energy = 100*charge.balance([(1, 3, stored["mu"], 3)], stored["spin_a"])[2][1]
    return [("W with charge", float(np.max(abs(fast/exact - 1))), LIMIT_FAST),
            ("W with charge, precise", float(np.max(abs(np.array(again)/exact[::6] - 1))), 1e-13),
            ("W with charge, almost no mass", float(abs(pair/light - 1)), 1e-4),
            ("W with charge, stored emission", float(abs(energy/stored["energy_percent"] - 1)), 1e-4)]


def _jump_error():
    """The same for an alpha that jumps at kT = 0.2 GeV, (6035), for holes that start just above the jump and far above it."""
    jump, worst = temperature(1.0)/0.2, 0.0
    for largest in (0.999*jump, 1.001*jump, 1.01*jump, 1e12):
        M, tau = evaporation.lifetimes(lambda M: np.where(M < jump, 1e-4, 3e-4), largest)
        low = min(largest, jump)
        worst = _worst([worst, abs(tau[-1]*3*evaporation.RATE/((low**3 - 1)/1e-4 + (largest**3 - low**3)/3e-4) - 1)])
    return worst


def _order_error():
    """Heavy waves without rotation must be numbered by rising u, (6033): the largest step in the wrong direction."""
    from . import kerr_gravitino, kerr_massive_graviton
    worst = 0.0
    for module, m in ((kerr_gravitino, 0.5), (kerr_gravitino, 2.5), (kerr_massive_graviton, 0), (kerr_massive_graviton, 3)):
        u, nu = module.separations(np.array([0.4, 0.9]), 0.1, 0.0, m, 10)
        same = abs(np.diff(nu)) < 1e-9
        worst = _worst([worst, *np.maximum(-np.diff(u), 0)[same]])
    return worst


def _rule_errors():
    """One set of rules: the functions use "all" unless told otherwise, and the gluons of hadrons.py have the power of gluon.py."""
    import warnings

    from . import gluon
    M, worst = 3e10, 0.0
    same = _worst([abs(evaporation.alpha(M)/evaporation.alpha(M, "all") - 1), abs(evaporation.alpha_realistic(M)/evaporation.alpha_realistic(M, "all") - 1),
                   *abs(kerr_life.total_losses(M, 0.5)/kerr_life.total_losses(M, 0.5, "all") - 1)])
    t, w = np.polynomial.legendre.leggauss(300)
    for kT in (0.21, 1.0):                                 # (6036) times E, summed over the energies, in GeV per second
        M, m = temperature(1.0)/kT, gluon.MASS
        end = np.log(1 + 44*kT/m)
        E = m*np.exp(end*(t + 1)/2)
        have = np.sum(w*end/2*E*E*hadrons.emitted("gluon", M, E))
        want = float(gluon.power(m/kT))*evaporation.RATE/M**2*299792458.0**2/1.602176634e-10
        worst = _worst([worst, abs(have/want - 1)])
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        hadrons.jet_photons(1e7, ("up",))
        hot = len(found)
        hadrons.jet_photons(temperature(1.0)/20, ("up",))
    return [("rules, the same everywhere", same, 0.0), ("rules, power of the gluons", worst, 1e-5),
            ("rules, warning for hot holes", float(abs(hot - 1) + len(found) - hot), 0.0)]


def _benchmark_errors():
    """Two results of the whole package, (6037) and (6038), against the stored numbers."""
    from scipy.interpolate import PchipInterpolator
    life = evaporation.lifetimes(evaporation.alpha, 1e7)[1][-1]
    M, tau = evaporation.lifetimes(evaporation.alpha_realistic, 2e12)
    age = 4.350506727646e17                                # seconds: 13.79 billion years
    today = np.exp(PchipInterpolator(np.log(tau[1:]), np.log(M[1:]))(np.log(age)))
    return [("benchmark, life of 1e10 g", float(abs(life/397.342060373 - 1)), 1e-7),
            ("benchmark, mass that ends today", float(abs(today/5.22629204835e11 - 1)), 1e-7)]


def _losses_error(rows):
    """Losses of rotating holes against the stored values, for moderate rotation."""
    rows = [r for r in rows if 0.1 < float(r["spin_a"]) < 0.6]
    return _worst(abs(kerr.losses(float(r["spin"]), float(r["spin_a"]))[k]/float(r[name]) - 1)
               for r in rows for k, name in enumerate("fg"))


def _precise_error(rows, digits):
    worst = 0.0
    for r in rows:
        # The scalar set stores exact decimals; the random set stores double-precision numbers.
        x, mu = (float(r["x"]), float(r["mu"])) if "spin" in r else (r["x"], r["mu"])
        got = precise.transmission(float(r.get("spin", 0)), x, mu, float(r["ell"]),
                                   int(r.get("sign", 1)), digits=digits, check=False)
        old, ctx.prec = ctx.prec, 400
        worst = _worst([worst, abs(got.Gamma/arb(r["Gamma"]) - 1).mid()])
        ctx.prec = old
    return worst


def run():
    """Print one line per check and return True if all of them pass."""
    clock = time.perf_counter()
    old, new = _read("reference_scalar.csv"), _read("reference_random.csv")
    rotating, rotating_precise = _kerr_errors(_read("reference_kerr.csv"))
    scalar, scalar_precise = _mass_errors(
        "reference_kerr_scalar.csv", kerr_mass.scalar, lambda r: kerr_precise.transmission(0, **r), ("x", "mu", "spin_a", "ell", "m"), 10)
    spinor, spinor_precise = _mass_errors(
        "reference_kerr_spinor.csv", kerr_mass.spinor, lambda r: kerr_precise.spinor(**{**r, "sign": int(r["sign"])}),
        ("x", "mu", "spin_a", "j", "m", "sign"), 10)
    still, still_precise = _proca_errors("reference_proca.csv", proca.transmission, proca_precise.transmission, ("x", "mu", "ell"), 12)
    turning, turning_precise = _proca_errors(
        "reference_kerr_proca.csv", kerr_proca.transmission, kerr_proca_precise.transmission, ("x", "mu", "spin_a", "ell", "m"), 6)
    checks = [
        (f"fast, {len(old)} scalar values", _fast_error(old), LIMIT_FAST),
        (f"fast, {len(new)} random values", _fast_error(new), LIMIT_FAST),
        ("precise, 12 scalar values", _precise_error(old[::27], 40), 1e-38),
        ("precise, 28 random values", _precise_error(new[::103], 18), LIMIT_PRECISE),
        ("massless power, four spins", _worst(
            abs(power(s)/4/p - 1) for s, p in
            ((0, 7.438686938e-5), (0.5, 4.091652712e-5), (1, 1.681927393e-5), (2, 1.918369962e-6))),
         1e-9),
        ("energy integral, 60 or 100 points", _integral_error(), 1e-10),
        ("rotating, 84 random values", rotating, LIMIT_FAST),
        ("rotating, precise, 7 values", rotating_precise, 1e-14),
        ("rotating, power at rest", _worst(
            abs(kerr.losses(s, 0.0)[0]/p - 1) for s, p in
            ((0, 7.438686938e-5), (0.5, 4.091652712e-5), (1, 1.681927393e-5), (2, 1.918369962e-6))), 1e-8),
        ("rotating, stored losses", _losses_error(_read("kerr_losses.csv")), LIMIT_FAST),
        ("mass and rotation, spin 0", scalar, LIMIT_FAST),
        ("mass and rotation, spin 0, precise", scalar_precise, 1e-14),
        ("mass and rotation, spin 1/2", spinor, LIMIT_FAST),
        ("mass and rotation, 1/2, precise", spinor_precise, 1e-14),
        ("mass and rotation, stored losses", _table_error(), 1e-4),
        ("W and Z at rest", still, LIMIT_FAST),
        ("W and Z at rest, precise", still_precise, 1e-13),
        ("W and Z, rotating", turning, LIMIT_FAST),
        ("W and Z, rotating, precise", turning_precise, 1e-11),
        ("W and Z, published values (%)", _amplification_error(), 0.051),
        ("W and Z, stored losses", _proca_table_error(), 1e-4)]
    checks += [("order of heavy waves, no rotation", _order_error(), 1e-9),
               ("a failed calculation is noticed", 0.0 if np.isnan(_worst([0.0, np.nan, 1.0])) else 1.0, 0.0)]
    checks += _photon_errors() + _missing_errors() + _charged_w_errors() + _rule_errors() + _benchmark_errors()
    if native.available():
        checks.append((f"C++, {len(new)} random values", _native_error(new), LIMIT_FAST))
    else:
        print("  skip  C++ solver: no compiler found, fast.py is used instead")
    checks += [("power curves, 8 values", _curve_error(), LIMIT_FAST), ("lifetime integral", _lifetime_error(), 1e-12),
               ("lifetime integral with a jump", _jump_error(), 1e-9),
               ("lives, all with mass, no rotation", _full_life_error(), 2e-3), ("lives from the table, no rotation", _life_error(), 2e-3)]
    good = True
    for name, value, limit in checks:
        ok = value <= limit                                # False for nan
        good &= ok
        print(f"  {'pass' if ok else 'FAIL'}  {name:34s} worst {value:.1e}   limit {limit:.0e}")
    print(f"  {'All passed' if good else 'SOMETHING FAILED'} in {time.perf_counter() - clock:.1f} s")
    return good


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
