"""Rotating (Kerr) holes, massless waves.

Units: r_s = 2GM/c^2 = 1 and x = r_s E/(hbar c), as in the other modules.
spin_a is the spin a_* of the hole, 0 <= a_* < 1; in these units a = a_*/2.
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange

ORDER = 45                                                 # order of the Taylor series


def horizons(spin_a):
    """(rho_+, rho_-) of (5857)."""
    d = np.sqrt((1 - spin_a)*(1 + spin_a))
    return (1 + d)/2, spin_a**2/(2*(1 + d))                # the second form avoids cancellation


def temperature(spin_a):
    """kT r_s/(hbar c), (5858). It is 1/(4 pi) without rotation."""
    return np.sqrt((1 - spin_a)*(1 + spin_a))/(4*np.pi*horizons(spin_a)[0])


def rotation(spin_a):
    """Angular velocity of the horizon in units of c/r_s, (5858)."""
    return spin_a/(2*horizons(spin_a)[0])


def separation(s, c, ell, m, extra=20):
    """The angular eigenvalue A of (5861) from the matrix (5863), for c = a x."""
    first = max(abs(m), abs(s))
    if ell < first or (ell - first) % 1 != 0 or (ell - s) % 1 != 0:
        raise ValueError("need ell = max(|m|, |s|), + 1, + 2, ...")
    place = round(ell - first)                             # number of smaller eigenvalues
    size = place + extra + int(2*abs(c))
    L = first + np.arange(size + 1.0)
    diagonal = np.zeros(size + 1)
    diagonal[L > 0] = -m*s/(L[L > 0]*(L[L > 0] + 1))       # (5862)
    N = L[1:]
    side = np.sqrt((N*N - m*m)*(N*N - s*s)/(4*N*N - 1))/N
    cosine = np.diag(diagonal) + np.diag(side, 1) + np.diag(side, -1)
    B = np.diag(L*(L + 1) - s*(s + 1)) - c*c*(cosine @ cosine) + 2*c*s*cosine
    return np.linalg.eigvalsh(B[:size, :size])[place]


def coupling(s, c, ell, m):
    """lambda of (5860) and (5861)."""
    return separation(s, c, ell, m) + c*c - 2*m*c


@njit(cache=True)
def _sum(y, t):
    """Value and derivative of sum y[n] t^n."""
    value, slope = 0j, 0j
    for n in range(ORDER, 0, -1):
        value = value*t + y[n]
        slope = slope*t + n*y[n]
    return value*t + y[0], slope


@njit(cache=True)
def _far(z, d, x, b0, b1, b2, c0, c1, g):
    """One of the two waves of (5868) at z, times e^(-g z): value, derivative, and whether the series is good enough."""
    B1, B2, C0, C1 = b1 + 2*g*d, b2 + 2*g, c0 + g*b0, c1 + g*b1 + g*g*d
    p = -C1/B2                                             # the leading power of z
    older, last, value, slope, size = 0j, 1 + 0j, 1 + 0j, p/z, 1.0
    for n in range(1, 200):
        e = p - n + 1
        new = -((e*(e - 1) + B1*e + C0)*last + (e + 1)*(e*d + b0)*older)/(B2*(e - 1) + C1)
        older, last = last, new
        term = new*z**(-n)
        if abs(term) > size and n > 3:                     # from here on the series gets worse
            break
        value, slope, size = value + term, slope + (p - n)*term/z, abs(term)
        if size < 1e-17*abs(value):
            break
    return value, slope + g*value, size < 1e-16*abs(value)


@njit(cache=True)
def _solve(s, x, a, m, lam):
    """Gamma of (5869) and the number of steps."""
    d = np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K = plus*x - a*m
    b0, b1, b2 = (1 - s)*d - 2j*K, 2*(1 - s) - 4j*x*plus, -2j*x                # (5867)
    c0, c1 = -(lam + 2*s) - 2j*x*(1 - 2*s)*plus, -2j*x*(1 - 2*s)
    if K == 0 and s % 1 == 0:
        return 0.0, 0                                      # exactly x = m Omega

    y = np.zeros(ORDER + 2, np.complex128)
    y[0] = 1
    for n in range(ORDER):                                 # at the horizon
        y[n + 1] = -((n*(n - 1) + b1*n + c0)*y[n]
                     + ((b2*(n - 1) + c1)*y[n - 1] if n else 0))/((n + 1)*(n*d + b0))
    z = min(0.3*d/(1 + abs(K)/d/2), 0.5/x)
    value, slope = _sum(y, z)
    logarithm, steps = 0.0, 0
    while steps < 20000:
        if x*z > 7:
            u, du, good = _far(z, d, x, b0, b1, b2, c0, c1, 0j)
            v, dv, fine = _far(z, d, x, b0, b1, b2, c0, c1, 2j*x)
            if good and fine:
                C = (value*dv - slope*v)/(u*dv - du*v)
                size = np.exp(-2*(np.log(abs(C)) + logarithm - (2*s - 1)*np.log(z)))
                if s == 0:
                    return K/x*size, steps
                if s == 0.5:
                    return size, steps
                if s == 1.5:
                    return x*x/(K*K + d*d/16)*size, steps                      # (5978)
                return (x/K if s == 1 else x**3/(K*(K*K + d*d/4)))*size, steps
        r = plus + z
        D, D1 = z*(z + d), 2*z + d
        h = min(0.5*z, 4/x, 5*D/(abs((r*r + a*a)*x - a*m) + 1e-300))
        q0, q1, p0 = b0 + b1*z + b2*z*z, b1 + 2*b2*z, c0 + c1*z
        y[0], y[1] = value, slope
        for n in range(ORDER - 1):
            y[n + 2] = -((n + 1)*(n*D1 + q0)*y[n + 1] + (n*(n - 1) + q1*n + p0)*y[n]
                         + ((b2*(n - 1) + c1)*y[n - 1] if n else 0))/((n + 2)*(n + 1)*D)
        value, slope = _sum(y, h)
        size = abs(value) + abs(slope)                     # keep the numbers near 1
        value, slope, logarithm = value/size, slope/size, logarithm + np.log(size)
        z, steps = z + h, steps + 1
    return np.nan, steps


@njit(cache=True, parallel=True)
def _solve_all(s, x, a, m, lam, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _solve(s[i], x[i], a[i], m[i], lam[i])


def transmission(s, x, spin_a, ell, m):
    """Gamma of (5869) for massless waves; any argument may be an array.

    Negative for a boson wave that the rotation amplifies (x < m Omega).
    Tested for spin_a up to 0.9999; nan if a wave needs too many steps (possible above 0.99999).
    """
    s, x, spin_a, ell, m = np.broadcast_arrays(*(np.asarray(v, float) for v in (s, x, spin_a, ell, m)))
    if not np.isin(s, (0, 0.5, 1, 1.5, 2)).all():
        raise ValueError("s must be 0, 0.5, 1, 1.5 or 2")
    if not ((x > 0).all() and (spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need x > 0 and 0 <= spin_a < 1")
    shape = s.shape
    s, x, a, ell, m = (np.array(v).ravel() for v in (s, x, spin_a/2, ell, m))
    lam = np.array([coupling(*v) for v in zip(s, a*x, ell, m)])
    out = np.zeros((len(x), 2))
    _solve_all(s, x, a, m, lam, out)
    return out[:, 0].reshape(shape)[()]


# --- Sums over all waves -----------------------------------------------------

@lru_cache(maxsize=None)
def _curves(s, m, top, count, nodes=48):
    """lambda(c) for the first `count` ell of one m, as Chebyshev polynomials on 0 <= c <= top."""
    c = top*(1 + np.cos(np.pi*(np.arange(nodes) + 0.5)/nodes))/2
    values = np.array([_all_separations(s, v, m, count) + v*v - 2*m*v for v in c])
    return np.polynomial.chebyshev.chebfit(2*c/top - 1, values, nodes - 1)


def _all_separations(s, c, m, count):
    """The first `count` eigenvalues of (5863) for one m."""
    first = max(abs(m), abs(s))
    N = first + np.arange(1.0, count + 24 + int(2*abs(c)))
    L = np.append(first, N)
    diagonal = np.zeros(len(L))
    diagonal[L > 0] = -m*s/(L[L > 0]*(L[L > 0] + 1))
    side = np.sqrt((N*N - m*m)*(N*N - s*s)/(4*N*N - 1))/N
    cosine = np.diag(diagonal) + np.diag(side, 1) + np.diag(side, -1)
    B = np.diag(L*(L + 1) - s*(s + 1)) - c*c*(cosine @ cosine) + 2*c*s*cosine
    return np.linalg.eigvalsh(B[:-1, :-1])[:count]


def wave_sum(s, x, spin_a, small=1e-11, angular=None):
    """(Q, J) of (5871) and (5872) for one spin s and arrays x and spin_a.

    angular : a function (s, c, ell, m) giving A, to be used instead of the exact values.
    """
    x, spin_a = np.broadcast_arrays(np.asarray(x, float), np.asarray(spin_a, float))
    shape, x, a = x.shape, np.array(x).ravel(), np.array(spin_a).ravel()/2
    heat, turn, c = temperature(2*a), rotation(2*a), a*x
    top = 2.0**np.ceil(np.log2(max(1.0, np.max(c))))       # 1, 2, 4, ...: the polynomials are used again
    peak = x*np.minimum(3, 1/np.maximum(turn, 1e-9))       # beyond this ell the terms only fall
    Q, J = np.zeros(len(x)), np.zeros(len(x))
    active, ell = np.arange(len(x)), s
    while len(active):
        n, count = len(active), int(2*ell) + 1
        ms = np.arange(count) - ell
        lam = np.empty((count, n))
        for row, m in zip(lam, ms):
            if angular is None:                            # polynomials for 16, 32, ... values of ell
                place = round(ell - max(abs(m), s))
                table = _curves(s, float(m), top, 16*2**max(0, int(np.ceil(np.log2((place + 1)/16)))))
                row[:] = np.polynomial.chebyshev.chebval(2*c[active]/top - 1, table[:, place])
            else:
                row[:] = angular(s, c[active], ell, m) + c[active]**2 - 2*m*c[active]
        turning, warm = ms[:, None]*turn[active], heat[active]
        y = (x[active] - turning)/warm
        keep = y < np.maximum(y.min(0), 0) + 60            # the others are smaller by a factor e^-60
        out, grid = np.zeros((keep.sum(), 2)), np.broadcast_to(ms[:, None].astype(float), y.shape)
        _solve_all(np.full(len(out), float(s)), np.broadcast_to(x[active], y.shape)[keep],
                   np.broadcast_to(a[active], y.shape)[keep], grid[keep], lam[keep], out)
        y, part = np.minimum(y[keep], 700), np.zeros((count, n))
        with np.errstate(divide="ignore", invalid="ignore"):
            part[keep] = out[:, 0]/(np.exp(y) + 1 if s % 1 else np.expm1(y))
        term = part.sum(0)
        Q[active] += term
        J[active] += (ms[:, None]*part).sum(0)
        active = active[~((term <= small*Q[active]) & (ell > peak[active] + s + 1))]
        ell += 1
    return Q.reshape(shape)[()], J.reshape(shape)[()]


# --- Loss of energy and angular momentum --------------------------------------

def _panels(s, spin_a, low, top):
    """Limits of the integration panels: fine near every x = m Omega, where the spectrum changes within a few kT."""
    heat, turn = temperature(spin_a), rotation(spin_a)
    marks = [low, top]
    if turn > 12*heat:
        marks += [m*turn for m in np.arange(s % 1, top/turn + 1) if low + 1e-9 < m*turn < top - 1e-9]
    limits = {low, top}
    marks = sorted(marks)
    for left, right in zip(marks, marks[1:]):
        width, middle = 4*heat, (left + right)/2
        limits |= {left, right}
        if right - left > 2*width:
            limits.add(middle)
            while width < (right - left)/2:
                limits |= {left + width, right - width}
                width *= 2.5
    limits, pieces = sorted(limits), []
    for left, right in zip(limits, limits[1:]):            # no panel wider than 0.25
        pieces += list(np.linspace(left, right, int(np.ceil((right - left)/0.25)) + 1)[:-1])
    return np.array(pieces + [top])


def losses(s, spin_a, nodes=10, small=1e-8):
    """Page's (f, g) of (5875) for one spin state: loss of mass and of angular momentum."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    power = torque = low = 0.0
    top = max(2.0, 4*rotation(spin_a))
    while True:
        limits = _panels(s, spin_a, low, top)
        half = np.diff(limits)/2
        x = (limits[:-1, None] + half[:, None]*(t + 1)).ravel()
        weight = (half[:, None]*w).ravel()
        Q, J = wave_sum(s, x, spin_a, small=small/100)
        more, turn = np.sum(weight*x*Q)/(2*np.pi), np.sum(weight*J)/(2*np.pi)
        power, torque = power + more, torque + turn
        if low and more < small*power:
            break
        low, top = top, top + 1.0
    return power/4, torque/(2*spin_a) if spin_a else np.nan
