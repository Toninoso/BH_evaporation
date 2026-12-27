"""Fast greybody solver: the method of precise.py in double precision.

The kernels use only loops and small arrays, so they compile with numba now
and can be copied almost line by line to C++ later.
"""
from collections import namedtuple

import numpy as np
from numba import njit, prange

from . import precise
from .equations import coefficients

Result = namedtuple("Result", "Gamma Reflection error radius steps")
ORDER, JETS, START = 32, 16, 7.0       # Taylor order, orders in 3.3, k*rho to stop at
SMALL = 2e-16


@njit(cache=True)
def _series(A, r0, s, C, horizon):
    """Fill C[n] of (5816) if horizon, else of (5818); C[0] is given."""
    P, B = np.zeros(6), np.zeros((5, 2, 2), np.complex128)
    cube = (r0**3, 3*r0*r0, 3*r0, 1.0)
    for j in range(4):
        P[j] += (r0 - 1)*cube[j]
        P[j+1] += cube[j]
    for k in range(5):
        binomial, m = 1.0, 4 - k
        for j in range(m + 1):
            B[j] += A[k]*(binomial*r0**(m - j))
            binomial *= (m - j)/(j + 1)
    for n in range(1, len(C)):
        a = b = 0j
        for j in range(1, min(n, 5 if not horizon else 4) + 1):
            # horizon: C[n-j] with B[j];  ordinary point: C[n-j] with B[j-1]
            i = j if horizon else j - 1
            k = n - j
            p = P[i+1]*(k + s if horizon else k)
            a += (B[i, 0, 0] - p)*C[k, 0] + B[i, 0, 1]*C[k, 1]
            b += B[i, 1, 0]*C[k, 0] + (B[i, 1, 1] - p)*C[k, 1]
        if horizon:
            d = n + s
            m00, m11 = d - B[0, 0, 0], d - B[0, 1, 1]
            det = m00*m11 - B[0, 0, 1]*B[0, 1, 0]
            C[n, 0] = (m11*a + B[0, 0, 1]*b)/det
            C[n, 1] = (m00*b + B[0, 1, 0]*a)/det
        else:
            C[n, 0], C[n, 1] = a/(P[0]*n), b/(P[0]*n)


@njit(cache=True)
def _advance(C, h):
    """Sum the series; shorten h until its last terms are negligible."""
    N = len(C) - 1
    while True:
        a = b = 0j
        for n in range(N, -1, -1):
            a, b = a*h + C[n, 0], b*h + C[n, 1]
        last = (abs(C[N, 0]) + abs(C[N, 1]))*h**N + (abs(C[N-1, 0]) + abs(C[N-1, 1]))*h**(N-1)
        size = abs(a) + abs(b)
        if last <= SMALL*size or h < 1e-12:
            return a, b, h
        h *= max(0.5, min(0.95, (0.5*SMALL*size/last)**(1.0/N)))


@njit(cache=True)
def _outgoing_ratio(A, r):
    """g = Y2/Y1 of the outgoing wave from (5822), and its last correction."""
    M = JETS
    u, power, tmp = np.zeros(M, np.complex128), np.zeros(M, np.complex128), np.zeros(M, np.complex128)
    for n in range(M):
        u[n] = (-1.0)**n / r**(n + 1)
    power[0] = 1
    a = np.zeros((2, 2, M), np.complex128)
    for k in range(5):
        for p in range(2):
            for w in range(2):
                a[p, w] += A[k, p, w]*power
        for n in range(M):
            tmp[n] = 0
            for i in range(n + 1):
                tmp[n] += power[i]*u[n-i]
        power[:] = tmp
    half, f = (a[0, 0] - a[1, 1])/2, -u
    f[0] += 1
    square = np.zeros(M, np.complex128)
    for n in range(M):
        for i in range(n + 1):
            square[n] += half[i]*half[n-i]
    g, dg, root = np.zeros(M, np.complex128), np.zeros(M, np.complex128), np.zeros(M, np.complex128)
    best, smallest, previous = 0j, 1e300, 0j
    for turn in range(M):
        m = M - turn
        for n in range(m):
            t = square[n]
            for i in range(n + 1):
                t += a[0, 1, i]*(a[1, 0, n-i] - dg[n-i])
            if n == 0:
                z = np.sqrt(t)
                root[0] = z if z.imag > 0 else -z
            else:
                for i in range(1, n):
                    t -= root[i]*root[n-i]
                root[n] = t/(2*root[0])
        for n in range(m):
            t = a[1, 0, n] - dg[n]
            for i in range(1, n + 1):
                t -= (root[i] + half[i])*g[n-i]
            g[n] = t/(root[0] + half[0])
        if turn:
            change = abs(g[0] - previous)
            if change < smallest:
                best, smallest = g[0], change
            elif change > 100*smallest:
                break
            if smallest < SMALL*abs(best):
                break
        previous = g[0]
        for n in range(m - 1):
            t = 0j
            for i in range(n + 1):
                t += f[i]*(n - i + 1)*g[n-i+1]
            dg[n] = t
    return best, smallest


@njit(cache=True)
def _solve(A, H, x, tol):
    """Return Gamma, R, relative error estimate of Gamma, radius, steps."""
    C, s = np.zeros((ORDER + 1, 2), np.complex128), -1j*x
    A1 = A[0] + A[1] + A[2] + A[3] + A[4]
    C[0, 0], C[0, 1] = 1, (s - A1[0, 0])/A1[0, 1]
    H1 = H[0] + H[1]
    T = 0j
    for p in range(2):
        for w in range(2):
            T += np.conj(C[0, p])*H1[p, w]*C[0, w]
    T = abs(T)
    _series(A, 1.0, s, C, True)
    y0, y1, h = _advance(C, 0.45)
    r, target = 1 + h, START
    for steps in range(1, 5000):
        u = 1/r
        M = A[0] + u*(A[1] + u*(A[2] + u*(A[3] + u*A[4])))
        square = -(0.25*(M[0, 0] - M[1, 1])**2 + M[0, 1]*M[1, 0])
        k = np.sqrt(abs(square))
        if square.real > 0 and k*r > target and r > 2:
            g, dg = _outgoing_ratio(A, r)
            h00, h01 = H[0, 0, 0] + u*H[1, 0, 0], H[0, 0, 1] + u*H[1, 0, 1]
            h10, h11 = H[0, 1, 0] + u*H[1, 1, 0], H[0, 1, 1] + u*H[1, 1, 1]
            norm = (h00 + h01*g + np.conj(g)*(h10 + h11*g)).real
            c0, c1 = h00 + np.conj(g)*h10, h01 + np.conj(g)*h11
            part = c0*y0 + c1*y1
            O = abs(part)**2/norm
            wrong = dg*(abs(h10*y0) + abs(h11*y1))
            wrong += 3*SMALL*np.sqrt(steps)*(abs(c0*y0) + abs(c1*y1))
            # the factor 10 is a safety margin, chosen by testing
            error = 10*(2*abs(part)*wrong + wrong**2)/norm/(T + O) + 1e-14
            if (norm > 0 and error < tol) or target > 1e3:
                return T/(T + O), O/(T + O), error, r, steps
            target *= 1.3
        C[0, 0], C[0, 1] = y0, y1
        _series(A, r, s, C, False)
        y0, y1, h = _advance(C, min(0.45*(r - 1), 6*(r - 1)/(r*k + 1e-300)))
        r += h
    return np.nan, np.nan, np.inf, r, steps


@njit(cache=True, parallel=True)
def _solve_all(A, H, x, tol, out):
    for i in prange(len(x)):
        (out[i, 0], out[i, 1], out[i, 2], out[i, 3], out[i, 4]) = _solve(A[i], H[i], x[i], tol)


def transmission(spin, x, mu, ell, sign=1, tol=1e-10, limit=1e-8, fallback=True):
    """Transmission of one wave, or of many if x, mu, ell or sign are arrays.

    tol      : error estimate at which the outward walk stops
    limit    : waves whose estimate stays above this go to the precise solver
    """
    x, mu, ell, sign = np.broadcast_arrays(np.asarray(x, float), np.asarray(mu, float), ell, sign)
    if spin == 1.5:                                        # kerr.py solves it, without an error estimate of its own
        from . import kerr
        if np.any(mu != 0):
            raise ValueError("spin 1.5 is available for massless fields only")
        G = kerr.transmission(1.5, x, 0.0, ell, 0.5)
        return Result(G, 1 - G, *(np.full(x.shape, np.nan)[()] for _ in range(3)))
    shape = x.shape
    x, mu, ell, sign = (np.ravel(v) for v in (x, mu, ell, sign))
    if not np.all((x > 0) & (mu >= 0) & (x >= mu)):
        raise ValueError("need x > 0 and x >= mu >= 0")
    A, H = np.empty((len(x), 5, 2, 2), complex), np.empty((len(x), 2, 2, 2), complex)
    if spin in (1, 2) and np.any(mu != 0):
        raise ValueError("spins 1 and 2 are available for massless fields only")
    waves = np.stack([ell, sign], 1).astype(float)
    for wave in np.unique(waves, axis=0):                  # one call for all energies of a wave
        some = np.flatnonzero((waves == wave).all(1))
        a, h = coefficients(spin, x[some], 0 if spin in (1, 2) else mu[some], wave[0], int(wave[1]))
        for place in np.ndindex(5, 2, 2):
            A[(some, *place)] = a[place[0]][place[1]][place[2]]
        for place in np.ndindex(2, 2, 2):
            H[(some, *place)] = h[place[0]][place[1]][place[2]]
    out = np.empty((len(x), 5))
    _solve_all(A, H, x, tol, out)
    if fallback:
        for i in np.flatnonzero(~(out[:, 2] <= limit)):
            p = precise.transmission(spin, float(x[i]), float(mu[i]), float(ell[i]),
                                     int(sign[i]), digits=18, check=False)
            out[i] = float(p.Gamma), float(p.Reflection), 1e-16, p.radius, -p.steps
    return Result(*(v.reshape(shape)[()] for v in out.T))
