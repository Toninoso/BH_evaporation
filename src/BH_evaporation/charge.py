"""Particles with mass and electric charge around rotating holes with a small charge.

Units: r_s = 2GM/c^2 = 1, x = r_s E/(hbar c), mu = r_s m c/hbar, spin_a = a_*. q = alpha c Z (6012): a particle with the charge c (in
units of e) and a hole with the charge Z. q > 0 pushes the particle away. The hole's charge is far too small to change its gravity.
These are the solvers of kerr_mass.py with one more term in K, (6013).
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange

from .kerr import ORDER, _panels, _sum, rotation, separation, temperature
from .kerr_mass import _eigenvalues, dirac_separation

ALPHA = 7.2973525693e-3                                    # the strength of the electric force


@njit(cache=True)
def _slope_charge(rho, x, mu, a, m, lam, q0):
    """v = R'/R of the wave going in, for (5895), and whether its series in 1/rho is good enough."""
    k, K0, b = np.sqrt((x - mu)*(x + mu)), a*(a*x - m), a*a
    A = (1.0, -2.0, 1 + 2*b, -2*b, b*b)                    # Delta^2, Delta Delta' and the rest of (5880)
    B = (0.0, 2.0, -3.0, 1 + 2*b, -b)
    rest = (k*k, mu*mu - 2*x*q0, 2*x*K0 + q0*q0 - lam - b*mu*mu, lam - 2*q0*K0, K0*K0 - b*lam)
    v, both = np.zeros(160, np.complex128), np.zeros(160, np.complex128)   # v, and v' + v^2
    v[0], both[0] = -1j*k, -k*k
    value, size, power = v[0], k, 1.0
    for n in range(1, 160):
        known = -(n - 1)*v[n - 1]
        for q in range(1, n):
            known += v[q]*v[n - q]
        total = known + (rest[n] if n < 5 else 0.0)
        for q in range(1, min(n, 4) + 1):
            total += A[q]*both[n - q] + B[q]*v[n - q]
        v[n] = total/(2j*k)
        both[n] = known - 2j*k*v[n]
        power /= rho
        term = abs(v[n])*power
        if term > size and n > 4:
            break
        value, size = value + v[n]*power, term
        if size < 1e-17*k:
            break
    return value, size < 3e-16*k


@njit(cache=True)
def _scalar_charge(x, mu, a, m, lam, q0):
    """Gamma of (5884) with charge, and the number of steps."""
    k = np.sqrt((x - mu)*(x + mu))
    d = np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K = plus*(x - q0) - a*m
    less = mu*mu/(x + k)                                   # x - k without cancellation
    b0, b1, b2 = d - 2j*K, 2 - 2j*(x - q0) - 2j*k*d, -2j*k        # (5882)
    c0 = -lam - (mu*plus)**2 - 1j*(x - q0) - 1j*k*d + 2*K*less    # (5883)
    c1 = 2*(x - q0)*less - mu*mu - 2j*k
    if K == 0:
        return 0.0, 0

    y = np.zeros(ORDER + 2, np.complex128)
    y[0] = 1
    for n in range(ORDER):                                 # at the horizon
        y[n + 1] = -((n*(n - 1) + b1*n + c0)*y[n]
                     + ((b2*(n - 1) + c1)*y[n - 1] if n else 0))/((n + 1)*(n*d + b0))
    z = min(0.3*d/(1 + abs(K)/d/2), 0.5/x)
    value, slope = _sum(y, z)
    logarithm, steps = 0.0, 0
    while steps < 20000:
        r = plus + z
        if k*r > 7:
            v, good = _slope_charge(r, x, mu, a, m, lam, q0)
            if good:                                       # (5895), with R'/R from (5881)
                front = -1j*K/(d*z) + 1j*(K - (x - q0)*d)/(d*(z + d)) - 1j*k
                part = abs(slope + (front - np.conj(v))*value)**2*z*(z + d)
                return 4*K*abs(v.imag)/part*np.exp(-2*logarithm), steps
        D, D1 = z*(z + d), 2*z + d
        h = min(0.5*z, 4/x, 5*D/(abs((r*r + a*a)*x - a*m - q0*r) + 1e-300))
        if z > 20:                                         # far away the true wave number is smaller than x
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k*k + 2*x*x/r + abs(lam)/(r*r)) + 1/z)))
        r0, r1, p0 = b0 + b1*z + b2*z*z, b1 + 2*b2*z, c0 + c1*z
        y[0], y[1] = value, slope
        for n in range(ORDER - 1):
            y[n + 2] = -((n + 1)*(n*D1 + r0)*y[n + 1] + (n*(n - 1) + r1*n + p0)*y[n]
                         + ((b2*(n - 1) + c1)*y[n - 1] if n else 0))/((n + 2)*(n + 1)*D)
        value, slope = _sum(y, h)
        size = abs(value) + abs(slope)                     # keep the numbers near 1
        value, slope, logarithm = value/size, slope/size, logarithm + np.log(size)
        z, steps = z + h, steps + 1
    return np.nan, steps


@njit(cache=True, parallel=True)
def _scalars_charge(x, mu, a, m, lam, q0, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _scalar_charge(x[i], mu[i], a[i], m[i], lam[i], q0[i])


def scalar(x, mu, spin_a, ell, m, q):
    """Gamma for spin 0 with charge; any argument may be an array. Negative if the hole amplifies the wave."""
    x, mu, spin_a, ell, m, q = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, mu, spin_a, ell, m, q)))
    if not ((mu >= 0).all() and (x > mu).all() and (spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need x > mu >= 0 and 0 <= spin_a < 1")
    shape = x.shape
    x, mu, a, ell, m, q = (np.array(v).ravel() for v in (x, mu, spin_a/2, ell, m, q))
    k = np.sqrt((x - mu)*(x + mu))
    lam = np.array([separation(0, *v) for v in zip(a*k, ell, m)]) + (a*x)**2 - 2*a*m*x    # (5880): the charge does not enter
    out = np.zeros((len(x), 2))
    _scalars_charge(x, mu, a, m, lam, q, out)
    return out[:, 0].reshape(shape)[()]


# --- Spin 1/2 --------------------------------------------------------------
@njit(cache=True)
def _incoming_charge(rho, x, mu, a, m, lam, q0):
    """q = G/F of the wave going in, from its series in 1/rho (5893), and whether the series is good enough."""
    k = np.sqrt((x - mu)*(x + mu))
    c, s = np.zeros(160, np.complex128), np.zeros(160, np.complex128)      # q rho and its square
    c[0] = -mu/(x + k)
    s[0] = c[0]*c[0]
    value, size, power, K0 = c[0], 1.0, 1.0, a*(a*x - m)
    for n in range(1, 160):
        c1, s1 = c[n - 1], s[n - 1]
        c2, s2, c3, s3 = (c[n - 2], s[n - 2], c[n - 3] if n > 2 else 0j, s[n - 3] if n > 2 else 0j) if n > 1 else (0j, 0j, 0j, 0j)
        square = 0j
        for q in range(1, n):
            square += c[q]*c[n - q]
        total = -n*c1 + (n - 1)*c2 - a*a*(n - 2)*c3 - 2j*K0*c2 + 2j*q0*c1 + c1 - c2/2
        total += -(lam if n == 1 else 0.0) - 1j*mu*square + (lam + 1j*mu)*s1 - (lam + 1j*mu*a*a)*s2 + lam*a*a*s3
        c[n] = total/(2j*k)
        s[n] = square + 2*c[0]*c[n]
        power /= rho
        term = abs(c[n])*power
        if term > size and n > 4:
            break
        value, size = value + c[n]*power, term
        if size < 1e-17:
            break
    return value/rho, size < 3e-16


@njit(cache=True)
def _spinor_charge(x, mu, a, m, lam, q0):
    """Gamma of (5892) with charge, and the number of steps."""
    k = np.sqrt((x - mu)*(x + mu))
    d = np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K, K1 = plus*(x - q0) - a*m, 2*plus*x - q0
    F, G = np.zeros(ORDER + 1, np.complex128), np.zeros(ORDER + 1, np.complex128)
    F[0] = 1
    for n in range(ORDER + 1):                             # at the horizon, without the phase of (5891)
        total = (lam + 1j*mu*plus)*F[n]
        if n > 0:
            total += (2j*K1 - n)*G[n - 1] + 1j*mu*F[n - 1]
        if n > 1:
            total += 2j*x*G[n - 2]
        G[n] = total/(d*(n + 0.5) - 2j*K)
        if n < ORDER:
            F[n + 1] = ((lam - 1j*mu*plus)*G[n] - (1j*mu*G[n - 1] if n else 0))/(n + 1)
    z = min(0.3*d/(1 + abs(K)/d/2), 0.5/x, 0.5/(1 + lam*lam))
    f, g = _sum(F, z)[0], _sum(G, z)[0]
    logarithm, steps = 0.0, 0
    while steps < 20000:
        r = plus + z
        D, D1 = z*(z + d), 2*z + d
        if k*r > 7:
            q, good = _incoming_charge(r, x, mu, a, m, lam, q0)
            if good:                                       # (5892)
                return (1 - D*abs(q)**2)/abs(f - D*g*np.conj(q))**2*np.exp(-2*logarithm), steps
        K0, K1 = (r*r + a*a)*x - a*m - q0*r, 2*r*x - q0
        h = min(0.4*z, 2.5*D/(abs(K0) + np.sqrt(D*(lam*lam + (mu*r)**2))))
        if z > 20:                                         # far away the true wave number is smaller than x
            h = max(h, min(0.3*z, 2.5/(np.sqrt(abs(K0*K0/D - lam*lam - (mu*r)**2)/D) + 1/z)))
        up, down = lam + 1j*mu*r, lam - 1j*mu*r
        e0, e1, e2, e3 = D*down, D1*down - 1j*mu*D, down - 1j*mu*D1, -1j*mu
        F[0], G[0] = f, g
        for n in range(ORDER):
            A = (-1j*K0 - n*D1)*F[n] + e0*G[n]
            B = (1j*K0 - (n + 0.5)*D1)*G[n] + up*F[n]
            if n > 0:
                A += (-1j*K1 - n + 1)*F[n - 1] + e1*G[n - 1]
                B += (1j*K1 - n)*G[n - 1] + 1j*mu*F[n - 1]
            if n > 1:
                A += -1j*x*F[n - 2] + e2*G[n - 2]
                B += 1j*x*G[n - 2]
            if n > 2:
                A += e3*G[n - 3]
            F[n + 1], G[n + 1] = A/((n + 1)*D), B/((n + 1)*D)
        f, g = _sum(F, h)[0], _sum(G, h)[0]
        size = abs(f)
        f, g, logarithm = f/size, g/size, logarithm + np.log(size)
        z, steps = z + h, steps + 1
    return np.nan, steps


@njit(cache=True, parallel=True)
def _spinors_charge(x, mu, a, m, lam, q0, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _spinor_charge(x[i], mu[i], a[i], m[i], lam[i], q0[i])


def spinor(x, mu, spin_a, j, m, sign, q):
    """Gamma for spin 1/2 with charge; any argument may be an array. sign = 1 or -1 selects one of the two waves."""
    x, mu, spin_a, j, m, sign, q = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, mu, spin_a, j, m, sign, q)))
    if not ((mu >= 0).all() and (x > mu).all() and (spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need x > mu >= 0 and 0 <= spin_a < 1")
    shape = x.shape
    x, mu, a, j, m, sign, q = (np.array(v).ravel() for v in (x, mu, spin_a/2, j, m, sign, q))
    lam = np.array([dirac_separation(*v) for v in zip(a*x, a*mu, j, m, sign)])
    out = np.zeros((len(x), 2))
    _spinors_charge(x, mu, a, m, lam, q, out)
    return out[:, 0].reshape(shape)[()]


# --- Sums over all waves with mass -----------------------------------------
def wave_sum(s, x, mu, spin_a, q, small=1e-10, nodes=40):
    """(Q, J) of (6014) for one spin state with mass and charge; s = 0 or 0.5, x an array, the others numbers."""
    if s not in (0, 0.5):
        raise ValueError("only spin 0 and spin 1/2 are solved with mass")
    x, a = np.atleast_1d(np.asarray(x, float)), spin_a/2
    heat, turn, top = temperature(spin_a), rotation(spin_a), np.max(x)*(1 + 1e-9)
    if not (mu >= 0 and x.min() > mu):
        raise ValueError("need x > mu >= 0")
    points = np.cos(np.pi*(np.arange(nodes) + 0.5)/nodes)  # lambda as a polynomial in x between mu and top
    middle, half = (top + mu)/2, (top - mu)/2
    peak, reach = x*min(3, 1/max(turn, 1e-9)), 10 - np.log(small)
    Q, J, tables = np.zeros(len(x)), np.zeros(len(x)), {}
    active, ell = np.arange(len(x)), s
    while len(active):
        X, term, twist = x[active], np.zeros(len(active)), np.zeros(len(active))
        lowest = np.maximum((X - q - ell*turn)/heat, 0)
        job, spare = [], []
        for m in np.arange(int(2*ell) + 1) - ell:
            y = (X - q - m*turn)/heat
            keep = np.flatnonzero(y < lowest + reach)      # the others are too weak to matter
            if len(keep) == 0:
                continue
            place = round(ell - max(abs(m), s))
            count = 8*2**max(0, int(np.ceil(np.log2((place + 1)/8))))
            if (m, count) not in tables:
                values = _eigenvalues(s, mu, a, m, middle + half*points, count)
                tables[m, count] = np.polynomial.chebyshev.chebfit(points, values.reshape(nodes, -1), nodes - 1).reshape(values.shape)
            lam = np.polynomial.chebyshev.chebval((X[keep] - middle)/half, tables[m, count][:, :, place])
            for row in lam:
                job.append((X[keep], np.full(len(keep), m), row))
                spare.append((keep, y[keep]))
        if job:
            X1, M1, L1 = (np.concatenate(v) for v in zip(*job))
            keep, y = (np.concatenate(v) for v in zip(*spare))
            out = np.zeros((len(X1), 2))
            (_scalars_charge if s == 0 else _spinors_charge)(X1, np.full(len(X1), float(mu)), np.full(len(X1), a), M1, L1, np.full(len(X1), float(q)), out)
            if np.isnan(out[:, 0]).any():
                raise ArithmeticError("a wave gave no result: the energy is too close to the mass")
            y = np.minimum(y, 700)
            with np.errstate(divide="ignore", invalid="ignore"):
                part = out[:, 0]/np.expm1(y) if s == 0 else out[:, 0]/(np.exp(y) + 1)/2
            np.add.at(term, keep, part)
            np.add.at(twist, keep, M1*part)
        Q[active] += term
        J[active] += twist
        active = active[~((term <= small*Q[active]) & (ell > peak[active] + s + 1))]
        ell += 1
    return Q, J


def emission(s, mu, spin_a, q, nodes=8, small=1e-7):
    """One spin state of one kind of particle: (number, energy, angular momentum) per unit of time, (6014). Energy/4 is Page's f."""
    if s == 1:                                             # the W, mean of its three spin states
        from . import charged_w
        return charged_w.emission(mu, spin_a, q, nodes, small)
    t, w = np.polynomial.legendre.leggauss(nodes)
    v, w3 = np.polynomial.legendre.leggauss(4*nodes)
    v, total, low, top = (v + 1)/2, np.zeros(3), mu, max(mu + 1.0, 2.0, 4*rotation(spin_a))
    while True:
        limits = _panels(s, spin_a, low, top)
        half = np.diff(limits)/2
        x, weight = (limits[:-1, None] + half[:, None]*(t + 1)).ravel(), (half[:, None]*w).ravel()
        if low == mu:                                      # more points near the threshold, (5845)
            x = np.concatenate([low + 2*half[0]*v**3, x[nodes:]])
            weight = np.concatenate([half[0]*w3*3*v**2, weight[nodes:]])
        Q, J = wave_sum(s, np.maximum(x, mu*(1 + 2e-6)), mu, spin_a, q, small/100, 24)
        more = np.array([np.sum(weight*Q), np.sum(weight*x*Q), np.sum(weight*J)])/(2*np.pi)
        total += more
        if low > mu and abs(more[1]) <= small*abs(total[1]):
            return total
        low, top = top, top + 1.0


# --- The charge of the hole ----------------------------------------------------
@lru_cache(maxsize=None)
def _polynomial(s, mu, spin_a, largest, nodes=9):
    """ln(number), ln(energy) and angular momentum/number as polynomials in q between -largest and largest."""
    points = np.cos(np.pi*(np.arange(nodes) + 0.5)/nodes)
    n, e, j = np.array([emission(s, mu, spin_a, largest*p, 6, 1e-6) for p in points]).T
    return np.polynomial.chebyshev.chebfit(points, np.stack([np.log(n), np.log(e), j/n], 1), nodes - 1)


def _rates(curve, place):
    n, e, j = np.polynomial.chebyshev.chebval(place, curve)
    return np.stack([np.exp(n), np.exp(e), j*np.exp(n)], -1)


def balance(particles, spin_a=0.0, own=0.5, largest=20):
    """The charge of a hole that emits charged particles: (Z, probability of Z, changes), (6015) and (6016).

    particles : a list of (spin, states of the particle without its antiparticle, mu, charge in thirds of e). Spin 1 is the W, with 3 states.
    own       : the particle feels the charge Z - own*c. 0.5: from the energy of the electric field; 1: the charge after it has left (Page 1977).
    changes   : relative change of the number, energy and angular momentum of all these particles together, against no charge at all.
    """
    thirds = np.arange(-3*largest, 3*largest + 1)
    flow, sums, neutral = np.zeros((len(thirds), len(thirds))), np.zeros((len(thirds), 3)), np.zeros(3)
    for s, states, mu, c in particles:
        reach = ALPHA*abs(c)/3*(largest + abs(c)/3)
        curve = _polynomial(s, mu, spin_a, reach)
        neutral += 2*states*_rates(curve, 0.0)
        for charge in (c, -c):
            q = ALPHA*charge/3*(thirds - own*charge)/3
            rate = states*_rates(curve, q/reach)
            sums += rate
            to = np.arange(len(thirds)) - charge           # the hole loses what the particle takes
            fine = (to >= 0) & (to < len(thirds))
            np.add.at(flow, (to[fine], np.flatnonzero(fine)), rate[fine, 0])
    flow -= np.diag(flow.sum(0))
    steps = np.gcd.reduce([c for *_, c in particles])      # without quarks only whole charges occur
    use = thirds % steps == 0
    matrix = np.vstack([flow[np.ix_(use, use)], np.ones(use.sum())])
    chance = np.linalg.lstsq(matrix, np.append(np.zeros(use.sum()), 1.0), rcond=None)[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return thirds[use]/3, chance, chance@sums[use]/neutral - 1
