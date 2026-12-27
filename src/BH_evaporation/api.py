"""One entrance to all solvers: transmission() for a single wave, spectrum() for the particles that a hole emits."""
import numpy as np

WAVES = {0.5: ("+", "-"), 1: ("odd", "even", "long")}


def transmission(spin, x, mu=0.0, spin_a=0.0, ell=None, m=None, wave=None, q=0.0):
    """Gamma: the part of a wave that passes the barrier of the hole. Negative if the hole amplifies the wave.

    spin   : 0, 0.5, 1, 1.5 or 2
    x      : energy, r_s E/(hbar c), with r_s = 2GM/c^2 also for rotating holes
    mu     : mass of the particle, r_s m c/hbar, smaller than x
    spin_a : rotation a_* of the hole, 0 <= a_* < 1
    ell    : total angular momentum of the wave: spin, spin + 1, ... (default: the lowest). For spin 1 with mass and wave "long" from 0
    m      : its part along the axis of the hole, -ell ... ell (default: ell). Without rotation it does not matter
    wave   : needed only where the mass gives several waves with the same ell and m:
             spin 1/2: "+" (default) or "-"
             spin 1:   "odd", "even" or "long"
             spin 3/2 and 2: a number 0, 1, 2, ... that counts all waves of one m; ell is not used then
    q      : charge of the particle times charge of the hole times 1/137.036, in units of e^2 (spin 0, 1/2 and 1)

    x may be an array. For spin 0, 1/2 and 1 every other argument except spin and wave may be one too.
    """
    if spin not in (0, 0.5, 1, 1.5, 2):
        raise ValueError("spin must be 0, 0.5, 1, 1.5 or 2")
    massive, charged = _all_or_none(mu, "mu"), _all_or_none(q, "q")
    if massive and spin >= 1.5:
        return _numbered(spin, x, mu, spin_a, ell, m, wave, charged)
    names = WAVES.get(spin, ()) if spin == 0.5 or massive else ()
    if wave is None and spin != 1:
        wave = names[0] if names else None
    if wave not in names and not (wave is None and not names):
        raise ValueError(f"wave must be one of {names}" if names else "these waves need no argument wave")
    if ell is None:
        ell = 0 if wave == "long" else spin
    lowest = 0 if wave == "long" or (charged and massive and wave == "even") else spin
    ell = np.asarray(ell, float)
    m = ell if m is None else np.asarray(m, float)
    x, spin_a = np.asarray(x, float), np.asarray(spin_a, float)
    if not ((x >= mu).all() and np.all(np.asarray(mu) >= 0) and (x > 0).all()):
        raise ValueError("need x > mu >= 0: a particle with less energy than its mass cannot escape")
    if not ((spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need 0 <= spin_a < 1")
    if not (np.all(ell >= lowest) and np.all((ell - spin) % 1 == 0) and np.all(abs(m) <= ell) and np.all((ell - m) % 1 == 0)):
        raise ValueError(f"need ell = {lowest}, {lowest + 1}, ... and m = -ell, -ell + 1, ..., ell")
    sign = -1 if wave == "-" else 1
    if charged:
        return _charged(spin, x, mu, spin_a, ell, m, wave, sign, q, massive)
    if spin == 1 and massive:
        from . import kerr_proca, proca
        kind = names.index(wave)
        if np.any(spin_a > 0):                             # an array may contain 0, which kerr_proca does not solve
            return kerr_proca.transmission(kind, x, mu, np.maximum(spin_a, 1e-9), ell, m)
        return proca.transmission(kind, x, mu, ell)
    if np.any(spin_a > 0):
        from . import kerr, kerr_mass
        if spin == 0 and massive:
            return kerr_mass.scalar(x, mu, spin_a, ell, m)
        if spin == 0.5 and massive:
            return kerr_mass.spinor(x, mu, spin_a, ell, m, sign)
        return kerr.transmission(spin, x, spin_a, ell, m)
    from . import fast
    return fast.transmission(spin, x, mu, ell, sign).Gamma


def _all_or_none(value, name):
    """True if all values differ from zero, False if none does."""
    some = np.asarray(value) != 0
    if some.any() and not some.all():
        raise ValueError(f"an array {name} must not mix zero with other values: use two calls")
    return bool(some.any())


def _numbered(spin, x, mu, spin_a, ell, m, wave, charged):
    """Spin 3/2 and 2 with mass, where the waves of one m are counted."""
    from . import kerr_gravitino, kerr_massive_graviton
    if charged:
        raise ValueError("electric charge is available for spin 0, 1/2 and 1 only")
    if ell is not None:
        raise ValueError("spin 3/2 and 2 with mass: give m and wave (a number from 0) instead of ell")
    if np.ndim(mu) or np.ndim(spin_a) or np.ndim(m) or np.ndim(wave):
        raise ValueError("spin 3/2 and 2 with mass: only x may be an array")
    _large_enough(spin, mu)
    number, module = 0 if wave is None else wave, kerr_gravitino if spin == 1.5 else kerr_massive_graviton
    if isinstance(number, str) or number < 0 or number % 1:
        raise ValueError("wave must be a number 0, 1, 2, ...")
    x = np.asarray(x, float)
    found = module.transmission(x.ravel(), mu, spin_a, spin % 1 if m is None else m, int(number) + 1)[0][:, -1]
    return found.reshape(x.shape)[()]


def _large_enough(spin, mu):
    least = {1.5: 0.0125, 2: 0.025}[spin]
    if mu < least:
        raise ValueError(f"spin {spin} with a mass needs mu >= {least}; for smaller ones digits are lost")


def _charged(spin, x, mu, spin_a, ell, m, wave, sign, q, massive):
    from . import charge, charged_w
    if spin == 0:
        return charge.scalar(x, mu, spin_a, ell, m, q)
    if spin == 0.5:
        return charge.spinor(x, mu, spin_a, ell, m, sign, q)
    if spin == 1 and not massive:
        return charged_w.light(x, spin_a, ell, m, q)
    if spin != 1:
        raise ValueError("electric charge is available for spin 0, 1/2 and 1 only")
    if np.any(spin_a > 0):
        raise ValueError("spin 1 with mass, charge and rotation is only approximated: see charged_w.turning")
    if wave == "long":
        raise ValueError('the charge mixes "even" and "long": wave="even" gives the sum of both')
    return charged_w.transmission(1 if wave == "even" else 0, x, mu, ell, q)


def particles():
    """The particles that spectrum() knows by name: name -> (spin, number of states, rest energy in GeV)."""
    from .evaporation import COOL_PARTICLES, PARTICLES
    return {**PARTICLES, **COOL_PARTICLES}


def spectrum(particle, M, E, spin_a=0.0):
    """Particles per second and per GeV that leave the hole, all directions and all spin states, colours and antiparticles together.

    particle : a name from particles(), or your own as (spin, number of states, rest energy in GeV)
    M        : mass of the hole in kg
    E        : energy in GeV, one value or an array
    spin_a   : rotation a_* of the hole, 0 <= a_* < 1

    Only what the hole itself emits: decays that follow are in decays.py and hadrons.py. The charge of the particles is ignored (below 1%).
    """
    from . import gluon, kerr, kerr_gravitino, kerr_mass, kerr_massive_graviton, kerr_proca, proca
    from .physical import HBAR, HBAR_C, radius
    from .sums import occupation
    if isinstance(particle, str) and particle not in particles():
        raise ValueError(f"unknown particle {particle!r}: use one of {', '.join(particles())}, or (spin, states, rest energy in GeV)")
    spin, states, rest = particles()[particle] if isinstance(particle, str) else particle
    if spin not in (0, 0.5, 1, 1.5, 2) or rest < 0 or not M > 0 or not 0 <= spin_a < 1:
        raise ValueError("need spin 0, 0.5, 1, 1.5 or 2, a rest energy >= 0, M > 0 and 0 <= spin_a < 1")
    E = np.asarray(E, float)
    scale = radius(M)/HBAR_C
    mu, rate, some = scale*rest, np.zeros(E.size), E.ravel() > rest*(1 + 2e-6)
    if some.any():
        x = scale*E.ravel()[some]
        if mu == 0:
            Q = kerr.wave_sum(spin, x, spin_a)[0]
        elif particle == "gluon":
            Q = gluon.wave_sum(x, mu, spin_a)[0]/2
        elif spin < 1:
            Q = kerr_mass.wave_sum(spin, x, mu, spin_a)[0]
        elif spin == 1:
            Q = kerr_proca.wave_sum(x, mu, spin_a)[0] if spin_a else occupation(1, x)*proca.wave_sums(x, mu).sum(0)/3
        else:
            _large_enough(spin, mu)
            module, count = (kerr_gravitino, 4) if spin == 1.5 else (kerr_massive_graviton, 5)
            Q = module.wave_sum(x, mu, spin_a)[0]/count
        rate[some] = states*Q/(2*np.pi*HBAR)
    return rate.reshape(E.shape)[()]
