"""Quick tests. The full comparison with all stored values is   python -m BH_evaporation.selftest"""
import csv
import warnings
from pathlib import Path

import numpy as np
import pytest

import BH_evaporation as bh
from BH_evaporation import evaporation, fast, hadrons, kerr, kerr_life, kerr_mass, kerr_proca, native, physical, selftest, sums

DATA = Path(bh.__file__).parent / "data"


def rows(name, step=1):
    with (DATA / name).open(newline="", encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items() if k != "case"} for r in csv.DictReader(f)][::step]


@pytest.mark.parametrize("name, step, call", [
    ("reference_random.csv", 40, lambda r: bh.transmission(r["spin"], r["x"], r["mu"], ell=r["ell"], wave=("+" if r["sign"] > 0 else "-") if r["spin"] == 0.5 else None)),
    ("reference_kerr.csv", 3, lambda r: bh.transmission(r["spin"], r["x"], 0, r["spin_a"], r["ell"], r["m"])),
    ("reference_kerr_scalar.csv", 2, lambda r: bh.transmission(0, r["x"], r["mu"], r["spin_a"], r["ell"], r["m"])),
    ("reference_kerr_spinor.csv", 2, lambda r: bh.transmission(0.5, r["x"], r["mu"], r["spin_a"], r["j"], r["m"], "+" if r["sign"] > 0 else "-")),
    ("reference_proca.csv", 1, lambda r: bh.transmission(1, r["x"], r["mu"], ell=r["ell"], wave=("odd", "even", "long")[int(r["kind"])])),
    ("reference_kerr_proca.csv", 2, lambda r: bh.transmission(1, r["x"], r["mu"], r["spin_a"], r["ell"], r["m"], ("odd", "even", "long")[int(r["kind"])])),
    ("reference_spin_3_2.csv", 3, lambda r: bh.transmission(1.5, r["x"], 0, r["spin_a"], r["ell"], r["m"])),
    ("reference_kerr_gravitino.csv", 8, lambda r: bh.transmission(1.5, r["x"], r["mu"], r["spin_a"], m=r["m"], wave=int(r["number"]))),
    ("reference_kerr_massive_graviton.csv", 8, lambda r: bh.transmission(2, r["x"], r["mu"], r["spin_a"], m=r["m"], wave=int(r["number"]))),
    ("reference_charge.csv", 2, lambda r: bh.transmission(r["spin"], r["x"], r["mu"], r["spin_a"], r["ell"], r["m"], ("+" if r["sign"] > 0 else "-") if r["spin"] else None, r["q"])),
    ("reference_charged_w.csv", 2, lambda r: bh.transmission(1, r["x"], r["mu"], ell=r["ell"], wave="even" if r["part"] else "odd", q=r["q"])),
])
def test_one_entrance_gives_the_stored_values(name, step, call):
    for r in rows(name, step):
        assert call(r) == pytest.approx(r["Gamma"], rel=1e-8, abs=0), r


def test_low_energy_limit_of_spin_0():
    x = 1e-3                                               # the cross section of a slow wave is the area of the horizon: Gamma = 4 x^2
    assert bh.transmission(0, x) == pytest.approx(4*x*x, rel=1e-2)


@pytest.mark.parametrize("spin_a", [0, 0.7])
def test_amplification_only_below_m_omega(spin_a):
    edge = kerr.rotation(spin_a) if spin_a else 0.1
    assert (bh.transmission(1, 0.9*edge, spin_a=spin_a, m=1) < 0) == (spin_a > 0)
    assert bh.transmission(1, 1.1*edge, spin_a=spin_a, m=1) > 0
    assert bh.transmission(0.5, 0.1*edge, spin_a=spin_a) > 0


@pytest.mark.parametrize("bad", [
    dict(spin=3, x=1), dict(spin=0, x=0.3, mu=0.5), dict(spin=0, x=-1), dict(spin=1, x=0.5, ell=0), dict(spin=1, x=0.5, mu=0.3),
    dict(spin=0, x=0.5, ell=1, m=2), dict(spin=0, x=0.5, spin_a=1), dict(spin=1, x=0.5, wave="odd"), dict(spin=2, x=0.5, q=0.1),
    dict(spin=1, x=0.5, mu=0.3, spin_a=0.5, q=0.1, wave="odd"), dict(spin=1.5, x=0.5, mu=0.3, ell=1.5), dict(spin=2, x=0.5, mu=0.001)])
def test_wrong_input_is_refused(bad):
    with pytest.raises(ValueError):
        bh.transmission(**bad)


def test_arrays():
    one = bh.transmission(1, [0.2, 0.5], spin_a=0.5)
    assert one.shape == (2,) and one[1] == bh.transmission(1, 0.5, spin_a=0.5)
    assert bh.spectrum("photon", 1e10, 1.0).shape == ()
    W = bh.transmission(1, 0.5, 0.3, [0, 1e-6], 0, 0, "long")
    assert W[0] == pytest.approx(W[1], rel=1e-9)


@pytest.mark.parametrize("name", ["photon", "electron", "Higgs", "Z", "gluon"])
def test_spectrum(name):
    M, (spin, states, rest) = 1e8, bh.particles()[name]
    E = rest + physical.temperature(M)*np.array([1.0, 3.0])
    rate = bh.spectrum(name, M, E)
    if spin < 1 or rest == 0:                              # another route
        assert rate == pytest.approx(states*physical.emission_rate(spin, M, E, rest), rel=1e-8)
    assert bh.spectrum(name, M, E, 1e-3) == pytest.approx(rate, rel=1e-3)
    if rest:
        assert bh.spectrum(name, M, 0.9*rest) == 0


def test_published_power():
    """Page 1976: 2.011e-4 for four states of massless neutrinos, two of photons and two of gravitons, hole at rest."""
    assert (4*sums.power(0.5) + 2*sums.power(1) + 2*sums.power(2))/4 == pytest.approx(2.011e-4, rel=3e-4)


def test_without_compiler(monkeypatch):
    x, ell = np.geomspace(0.05, 3, 20), 2
    with_compiler = native.transmission(1, x, 0, ell).Gamma
    monkeypatch.setattr(native, "_failed", True)
    monkeypatch.setattr(native, "_function", None)
    assert native.transmission([0.5]*20, x, 0.01, 1.5, -1).Gamma == pytest.approx(fast.transmission(0.5, x, 0.01, 1.5, -1).Gamma, rel=1e-12)
    assert native.transmission(1, x, 0, ell).Gamma == pytest.approx(with_compiler, rel=1e-8)


def test_life():
    M = 1e10
    at_rest = evaporation.lifetimes(evaporation.alpha_realistic, M)[1][-1]
    assert kerr_life.life(M, 0.001)[2][-1] == pytest.approx(at_rest, rel=2e-3)
    assert 0.5*at_rest < kerr_life.life(M, 0.9)[2][-1] < 0.65*at_rest


def test_lifetime_with_a_jump():
    """alpha = 1e-4 below the mass of the jump and 3e-4 above it: the integral is known exactly."""
    middle = physical.temperature(1.0)/0.2
    for largest in (middle*0.999, middle*1.001, middle*1.01, 1e12):
        M, tau = evaporation.lifetimes(lambda M: np.where(M < middle, 1e-4, 3e-4), largest)
        low = np.minimum(M, middle)
        exact = ((low**3 - 1)/1e-4 + (M**3 - low**3)/3e-4)/3/evaporation.RATE
        assert len(M) == 4001 and np.all(np.diff(M) > 0)
        assert tau[100:] == pytest.approx(exact[100:], rel=1e-9)


def test_selftest_notices_nan(monkeypatch):
    """A solver that returns only nan must not pass the self-test."""
    nothing = lambda *a, **k: (np.nan, np.nan)
    monkeypatch.setattr(kerr_mass, "losses", nothing)
    monkeypatch.setattr(kerr_proca, "losses", nothing)
    monkeypatch.setattr(kerr, "losses", nothing)
    monkeypatch.setattr(kerr_proca, "transmission", lambda kind, x, *a: np.full(np.shape(x), np.nan))
    monkeypatch.setattr(fast, "transmission", lambda spin, x, *a, **k: fast.Result(*[np.full(np.shape(x), np.nan)]*5))
    found = [selftest._worst([0.0, np.nan, 1.0]), selftest._table_error(), selftest._proca_table_error(), selftest._amplification_error(),
             selftest._losses_error(selftest._read("kerr_losses.csv")), selftest._fast_error(selftest._read("reference_random.csv")[:20])]
    assert np.isnan(found).all()


def test_too_hot_for_the_photon_table():
    """The table ends at 1000 GeV: a warning for a hole of 1057 GeV, none for one of 20 GeV."""
    with pytest.warns(UserWarning, match="too hot"):
        hadrons.jet_photons(1e7, ("up",))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hadrons.jet_photons(physical.temperature(1.0)/20, ("up",))
    for kT in (0.2, 1, 5, 20):
        assert hadrons.lost_share(physical.temperature(1.0)/kT) == 0
    assert hadrons.lost_share(1e7) == pytest.approx(0.99834, rel=1e-4)


def test_benchmarks():
    """The life of a hole of 1e7 kg and the first mass of the hole that ends today, (6037) and (6038)."""
    for name, error, limit in selftest._benchmark_errors():
        assert error < limit, name
