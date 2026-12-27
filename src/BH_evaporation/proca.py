"""Spin 1 with mass (W and Z) around holes at rest.

Units: r_s = 2GM/c^2 = 1, x = r_s E/(hbar c), mu = r_s m c/hbar.
Each ell has three waves: kind 0 "odd", kind 1 "even" (both become light for mu = 0) and kind 2 "long",
the longitudinal wave, which becomes a massless wave of spin 0. For ell = 0 only "long" exists.
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange
from scipy.interpolate import BarycentricInterpolator

ORDER = 45                                                 # order of the Taylor series
KINDS = ("odd", "even", "long")


def separation(kind, x, mu, ell):
    """nu of (5904): negative for the even wave, positive for the longitudinal one."""
    L = ell*(ell + 1.0)
    root = np.sqrt(x*x + 4*L*mu*mu)
    return np.where(kind == 1, -(x + root)/(2*np.maximum(L, 1e-300)), 2*mu*mu/(x + root))


@njit(cache=True)
def _product(p, q, out):
    out[:] = 0
    for i in range(len(p)):
        for j in range(len(q)):
            if i + j < len(out):
                out[i + j] += p[i]*q[j]


@njit(cache=True)
def _ingoing(rho, x, mu, L, alpha, beta, extra):
    """v = R'/R of the wave going in, and whether it is good enough.

    (5905) reads v' + v^2 + b v + c = 0. We repeat v = -b/2 - i sqrt(c - b^2/4 + v'), (5910), with Taylor series around rho.
    Every round costs one term of the series and makes v more accurate by about 1/(k rho).
    """
    N = 26
    k2, g, w = (x - mu)*(x + mu), np.zeros(N), np.zeros(N) # g = 1/(rho - 1), w = 1/q
    b, base = np.zeros(N), np.zeros(N)
    q0, q1 = alpha + beta*rho*rho, 2*beta*rho
    g[0], w[0] = 1/(rho - 1), 1/q0
    for n in range(1, N):
        g[n] = -g[n - 1]/(rho - 1)
        w[n] = -(q1*w[n - 1] + (beta*w[n - 2] if n > 1 else 0.0))/q0
    for n in range(N):
        older = w[n - 1] if n else 0.0
        # b = Delta'/Delta - 2 beta rho/q
        b[n] = (-1.0)**n/rho**(n + 1) + g[n] - 2*beta*(rho*w[n] + older)
        # c = x^2 rho^2/(rho-1)^2 - mu^2 rho/(rho-1) - L/(rho (rho-1)) - 2 rho nu x/(q (rho-1))
        square = (n + 1)*(-1.0)**n/(rho - 1)**(n + 2)      # 1/(rho - 1)^2
        base[n] = (k2 if n == 0 else 0.0) + x*x*(2*g[n] + square) - mu*mu*g[n] - L*(g[n] - (-1.0)**n/rho**(n + 1))
        mixed = 0.0
        for i in range(n + 1):
            mixed += (rho*w[i] + (w[i - 1] if i else 0.0))*g[n - i]
        base[n] -= 2*extra*mixed
    for n in range(N - 1, -1, -1):
        total = 0.0
        for i in range(n + 1):
            total += b[i]*b[n - i]
        base[n] -= total/4
    if base[0] <= 0:
        return 0j, False
    v, root, last, size = np.zeros(N, np.complex128), np.zeros(N, np.complex128), 0j, 1e300
    for turn in range(N - 1):
        top = N - turn
        for n in range(top):                               # root = sqrt(base + v')
            total = base[n] + ((n + 1)*v[n + 1] if turn else 0j)
            if n == 0:
                root[0] = np.sqrt(total)
            else:
                for i in range(1, n):
                    total -= root[i]*root[n - i]
                root[n] = total/(2*root[0])
        for n in range(top):
            v[n] = -b[n]/2 - 1j*root[n]
        step = abs(v[0] - last)/abs(v[0])
        if step > size and turn > 3:
            return last, size < 1e-14
        last, size = v[0], step
        if step < 1e-15:
            break
    return last, size < 1e-14


@njit(cache=True)
def _wave(x, mu, L, alpha, beta, extra):
    """Gamma of (5907) and the number of steps, for q = alpha + beta rho^2 and extra = nu x."""
    k = np.sqrt((x - mu)*(x + mu))
    less = mu*mu/(x + k)                                   # x - k without cancellation
    # Coefficients of (5905) in rising powers of z = rho - 1, all multiplied by q
    q = np.array([alpha + beta, 2*beta, beta])
    D, r = np.array([0.0, 1.0, 1.0]), np.array([1.0, 1.0])
    P, Q = np.zeros(5, np.complex128), np.zeros(5, np.complex128)
    S, t = np.zeros(5, np.complex128), np.zeros(5, np.complex128)
    phase = np.array([-1j*x, -1j*x - 1j*k, -1j*k])         # Delta times the slope of the known factors
    _product(q, D, P)
    _product(q, np.array([1 - 2j*x, 2 - 2j*x - 2j*k, -2j*k]), Q)
    _product(r, D, t)
    Q -= 2*beta*t
    _product(q, np.array([-L - mu*mu - 1j*x - 1j*k + 2*x*less, 2*x*less - mu*mu - 2j*k]), S)
    _product(r, phase, t)
    S -= 2*beta*t
    S[:3] -= 2*extra*np.array([1.0, 2.0, 1.0])
    y = np.zeros(ORDER + 2, np.complex128)
    y[0] = 1
    for n in range(ORDER):                                 # at the horizon
        total = 0j
        for i in range(0, 5):
            j = n - i
            if j >= 0:
                total += S[i]*y[j]
                if i < 4:
                    total += Q[i + 1]*j*y[j]
                if i < 3:
                    total += P[i + 2]*j*(j - 1)*y[j]
        y[n + 1] = -total/((n + 1)*(P[1]*n + Q[0]))
    z = min(0.3/(1 + x/2), 0.5/x)
    value, slope = 0j, 0j
    for n in range(ORDER, 0, -1):
        value, slope = value*z + y[n], slope*z + n*y[n]
    value = value*z + y[0]
    logarithm, steps = 0.0, 0
    p1, q1, s1 = np.zeros(5, np.complex128), np.zeros(5, np.complex128), np.zeros(5, np.complex128)
    while steps < 20000:
        rho = 1 + z
        d = z*rho
        if rho*rho*(k*k + 2*x*x/rho) > 60 + 2*L:
            v, good = _ingoing(rho, x, mu, L, alpha, beta, extra)
            if good:                                       # (5907)
                front = -1j*x/z - 1j*k                     # slope of the known factors
                here = alpha + beta*rho*rho
                part = abs(slope + (front - np.conj(v))*value)**2*d
                return 4*x/(alpha + beta)*abs(v.imag)*here/part*np.exp(-2*logarithm), steps
        h = min(0.4*z, 3/x, 4*d/(rho*rho*x))
        if z > 20:                                         # far away the true wave number is smaller than x
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k*k + 2*x*x/rho + L/(rho*rho)) + 1/z)))
        for source, target in ((P, p1), (Q, q1), (S, s1)): # the same polynomials around z
            target[:] = source
            for i in range(4):
                for j in range(3, i - 1, -1):
                    target[j] += z*target[j + 1]
        y[0], y[1] = value, slope
        for n in range(ORDER - 1):
            total = 0j
            for i in range(0, 5):
                j = n - i
                if j >= 0:
                    total += s1[i]*y[j] + q1[i]*(j + 1)*y[j + 1]
                    if i > 0:
                        total += p1[i]*(j + 2)*(j + 1)*y[j + 2]
            y[n + 2] = -total/((n + 2)*(n + 1)*p1[0])
        value, slope = 0j, 0j
        for n in range(ORDER, 0, -1):
            value, slope = value*h + y[n], slope*h + n*y[n]
        value = value*h + y[0]
        size = abs(value) + abs(slope)                     # keep the numbers near 1
        value, slope, logarithm = value/size, slope/size, logarithm + np.log(size)
        z, steps = z + h, steps + 1
    return np.nan, steps


@njit(cache=True, parallel=True)
def _waves(x, mu, L, alpha, beta, extra, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _wave(x[i], mu[i], L[i], alpha[i], beta[i], extra[i])


def transmission(kind, x, mu, ell):
    """Gamma of (5907). kind is 0 (odd), 1 (even) or 2 (longitudinal); any argument may be an array."""
    kind, x, mu, ell = np.broadcast_arrays(*(np.asarray(v, float) for v in (kind, x, mu, ell)))
    if not (np.isin(kind, (0, 1, 2)).all() and (mu > 0).all() and (x > mu).all() and (ell >= (kind < 2)).all()):
        raise ValueError("need kind 0, 1 or 2, x > mu > 0 and ell >= 1 (ell >= 0 for kind 2)")
    shape = x.shape
    kind, x, mu, ell = (np.array(v).ravel() for v in (kind, x, mu, ell))
    nu, odd = separation(kind, x, mu, ell), kind == 0
    out = np.zeros((len(x), 2))
    _waves(x, mu, ell*(ell + 1), np.where(odd, 0.0, 1.0), np.where(odd, 1.0, nu*nu), np.where(odd, 0.0, nu*x), out)
    return out[:, 0].reshape(shape)[()]


# --- Emission of a hole at rest ---------------------------------------------
Z_MAX = 45.0                                               # a particle this heavy is not emitted (e^-45)


def wave_sums(x, mu, small=1e-11):
    """Sum of (2 ell + 1) Gamma for the odd, even and longitudinal waves: shape (3, len(x))."""
    x, total = np.atleast_1d(np.asarray(x, float)), []
    for kind in range(3):
        part, active, ell = np.zeros(len(x)), np.arange(len(x)), int(kind < 2)
        while len(active):
            term = (2*ell + 1)*transmission(kind, x[active], mu, ell)
            if np.isnan(term).any():
                raise ArithmeticError("a wave gave no result")
            part[active] += term
            active = active[(term > small*part[active]) | (ell <= 3*x[active] + 1)]
            ell += 1
        total.append(part)
    return np.array(total)


def powers(mu, nodes=40):
    """The three parts of f in (5911), for one spin state: odd, even, longitudinal. Their sum is f."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    s, total = (t + 1)/2, np.zeros(3)
    for a, b in ((0, 0.25), (0.25, 1), (1, 3.5)):
        p = 3 if a == 0 else 1                             # more points near the threshold, (5845)
        x = np.maximum(mu + a + (b - a)*s**p, mu*(1 + 1e-7))
        total += (w*(b - a)/2*p*s**(p - 1)*x/np.expm1(4*np.pi*x)*wave_sums(x, mu)).sum(1)
    return total/(24*np.pi)


@lru_cache(maxsize=None)
def _curve(nodes=120):
    z = Z_MAX*(1 + np.cos(np.pi*np.arange(nodes)/(nodes - 1)))/2
    return BarycentricInterpolator(z, np.log([powers(max(v, 1e-4)/(4*np.pi)).sum() for v in z]))


def state_power(z):
    """f of one spin state of W or Z for z = mc^2/kT, in units of hbar c^6/(G M)^2."""
    z = np.asarray(z, float)
    return np.where(z < Z_MAX, np.exp(_curve()(np.minimum(z, Z_MAX))), 0.0)
