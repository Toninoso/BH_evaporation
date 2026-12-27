"""Spin 2 with mass around holes at rest and rotating holes.

Units as in kerr.py: r_s = 1, x = r_s E/(hbar c), mu = r_s m c/hbar, a = a_*/2.
For every whole number m the waves are numbered 0, 1, 2, ... in the order of falling nu, (6000). Near a_* = 0 that is the order of ell:
ell = 0 has one wave, ell = 1 has three, every other ell has five.
Without rotation all waves of one ell have the same nu, and they are numbered in the order of rising U.
Tested for mu >= 0.025; for smaller masses digits are lost in the coefficients of A.
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange

from . import kerr
from .kerr_gravitino import _add_one, _one_thread, _pool

ORDER = 45                                                 # order of the Taylor series
STATES = (2, 1, 0, -1, -2)
LIFT = {-2: 1.0, -1: np.sqrt(1.5), 0: np.sqrt(1.5), 1: 1.0, 2: 0.0}      # J_x of spin 2 between s and s + 1


# --- The angular part --------------------------------------------------------
@lru_cache(maxsize=None)
def _matrices(m, count):
    """s, ell, and the matrices cos(theta), sin(theta) J_x and T of (5999), for `count` values of ell."""
    place = {}
    for s in STATES:
        for l in range(abs(m), abs(m) + count):
            if l >= abs(s):
                place[s, l] = len(place)
    cosine, sine, ladder = (np.zeros((len(place), len(place))) for _ in range(3))
    for (s, l), i in place.items():
        for L in (l - 1, l, l + 1):
            if L < abs(m) or l == L == 0:
                continue
            front = np.sqrt((2*l + 1)/(2*L + 1))*_add_one(l, m, 0, L)
            if (s, L) in place:
                cosine[place[s, L], i] = front*_add_one(l, -s, 0, L)
            if (s + 1, L) in place:
                k = place[s + 1, L]
                sine[k, i] = sine[i, k] = np.sqrt(2)*LIFT[s]*front*_add_one(l, -s, -1, L)
        if (s + 1, l) in place:
            k = place[s + 1, l]
            ladder[k, i] = ladder[i, k] = LIFT[s]*np.sqrt((l - s)*(l + s + 1))
    s, l = np.array(list(place), float).T
    return s, l, (cosine + cosine.T)/2, sine, ladder


def separations(x, mu, spin_a, m, count):
    """(U, nu) of the first `count` waves for one m and an array of energies x: two arrays of shape (len(x), count)."""
    x, a = np.atleast_1d(np.asarray(x, float)), spin_a/2
    size = count//5 + 10 + int(2*a*x.max())
    s, l, cosine, sine, ladder = _matrices(int(m), size)
    X = x[:, None, None]
    first = mu*ladder + X*np.diag(s*s) - a*mu*X*sine + a*mu*mu*(cosine*s)
    second = a*a*(X - mu)*(X + mu)*(cosine@cosine) - 2*a*X*(cosine*s) + 2*a*mu*sine - np.diag(l*(l + 1))
    mixed = 0.37*first - second                            # both have the same eigenvectors; a mixture separates equal values
    v = np.concatenate(list(_pool.map(lambda part: np.linalg.eigh(part)[1], np.array_split(mixed, min(len(x), 4)))))
    v = v[:, :, :count + 8]                                # the others are not needed
    u, nu = (np.sum(v*(M@v), 1) for M in (first, second))
    order = np.lexsort((u, -np.round(nu, 9)), 1)[:, :count]     # equal nu (no rotation): by rising u, so that the numbers are the same on every computer
    return np.take_along_axis(u, order, 1), np.take_along_axis(nu, order, 1)


def _quartic(x, mu, a, m, U, nu):
    """The coefficients A_0 ... A_4 of (6002), and the right side of (6002) for n = 0: zero for a correct pair (U, nu)."""
    M, e, c, w = mu*mu, U - 4*x, a*a*x - a*m, nu + 2 + 2*a*m*x - a*a*x*x
    A = np.zeros(np.shape(U) + (8,), complex)
    A[..., 4] = M*M
    for n in range(4, -1, -1):
        rest = (1j*(2*x*n*(n - 1) - 6*x*n - 2*e)*A[..., n] + (n + 1)*(n*(n - 3) + w)*A[..., n + 1]
                + (n + 2)*(n + 1)*(1 - n + 2j*c)*A[..., n + 2] + a*a*(n + 3)*(n + 2)*(n + 1)*A[..., n + 3])
        if n:
            A[..., n - 1] = -rest/(M*(5 - n))
    return A[..., :5], rest


def check(U, nu, x, mu, spin_a, m):
    """How far nu is from the solution of the paper's equation between U and nu, (6002) with n = 0; relative to 1 + |nu|."""
    U, nu, h = np.asarray(U), np.asarray(nu), 1e-4
    here, above, below = (_quartic(x, mu, spin_a/2, m, U, v)[1] for v in (nu, nu + h, nu - h))
    return abs(here*2*h/(above - below))/(1 + abs(nu))


# --- The radial part ---------------------------------------------------------

@njit(cache=True)
def _polynomials(x, mu, a_, m, nu, A, r):
    """A and the coefficients P, Q, S of (5985), in powers of t = rho - r."""
    a = np.zeros(7, np.complex128)
    a[:5] = A
    for i in range(4):                                     # shift the polynomial to r
        for j in range(3, i - 1, -1):
            a[j] += r*a[j + 1]
    d1 = np.array([a[1], 2*a[2], 3*a[3], 4*a[4], 0, 0, 0])
    d2 = np.array([2*a[2], 6*a[3], 12*a[4], 0, 0, 0, 0])
    k2 = (x - mu)*(x + mu)
    D = np.array([r*r - r + a_*a_, 2*r - 1, 1])
    B = np.array([6*(r - 0.5) - 2j*x*r + 2j*a_*m, 6 - 2j*x])
    V = np.array([k2*r*r + x*x*r - 4j*x*r - 3j*x + 6 + nu, 2*k2*r + x*x - 4j*x, k2 + 0j])
    C = np.array([2*r - 1 + 1j*x*D[0], 2 + 1j*x*D[1], 1j*x*D[2]])
    C[:2] -= B
    P, Q, S = np.zeros(7, np.complex128), np.zeros(7, np.complex128), np.zeros(7, np.complex128)
    for i in range(7):
        for j in range(3):
            if i + j < 7:
                P[i + j] += a[i]*D[j]
                Q[i + j] -= D[j]*d1[i]
                S[i + j] += a[i]*V[j] + D[j]*d2[i] + C[j]*d1[i]
                if j < 2:
                    Q[i + j] += a[i]*B[j]
    return a, P, Q, S


@njit(cache=True)
def _flux(x, mu, a_, m, nu, U, r):
    """E and Z of (6004) and (6005)."""
    M, c = mu*mu, a_*a_*x - a_*m
    D, d, K = r*r - r + a_*a_, 2*r - 1, x*r*r + c
    w = M*r*r - nu + a_*a_*x*x - 2*a_*m*x
    E = 8*K**3 + 2*K*d*d + 2*U*D*D - 4*K*D*w - 4*x*r*d*D
    dK = 2*x*r
    dE = (24*K*K*dK + 2*dK*d*d + 8*K*d + 4*U*D*d - 4*dK*D*w - 4*K*d*w - 8*K*D*M*r - 4*x*(d*D + 2*r*D + r*d*d))
    N = (D*w*w - 4*K*K*w + 4*U*K*D - 2*w*D + M*D*(4*r - 2*r*r - 6*a_*a_)
         + 4*K*(x*r - 2*x*r*r + c - a_*m) + 12*x*r*(c + a_*m*r))
    Z = 2*d/D - 0.5*dE/E - 1j*((x*r - a_*m + K)/D + N/E)
    return E, Z


@njit(cache=True)
def _ingoing(P, Q, S):
    """v = y'/y of the wave going in, and whether it is good enough: v = -b/2 - i sqrt(c - b^2/4 + v'), as in (5910)."""
    N = 26
    b, base = np.zeros(N, np.complex128), np.zeros(N, np.complex128)
    for n in range(N):
        s, t = (Q[n], S[n]) if n < 7 else (0j, 0j)
        for i in range(1, min(n, 6) + 1):
            s -= P[i]*b[n - i]
            t -= P[i]*base[n - i]
        b[n], base[n] = s/P[0], t/P[0]
    for n in range(N - 1, -1, -1):
        for i in range(n + 1):
            base[n] -= b[i]*b[n - i]/4
    v, root, last, size = np.zeros(N, np.complex128), np.zeros(N, np.complex128), 0j, 1e300
    if base[0].real <= 0:
        return 0j, False
    for turn in range(N - 1):
        top = N - turn
        for n in range(top):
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
def _wave(x, mu, a_, m, U, nu, A, zeros):
    """Gamma of (5987) with the flux (6003), and the number of steps."""
    y = np.zeros(ORDER + 2, np.complex128)
    d = np.sqrt((1 - 2*a_)*(1 + 2*a_))
    plus = (1 + d)/2
    K = x*plus - a_*m
    a, P, Q, S = _polynomials(x, mu, a_, m, nu, A, plus)
    P[0] = 0
    H = 8*K*(4*K*K + d*d)*(K*K + d*d)/abs(a[0])**2
    y[0] = 1
    for n in range(ORDER):                                 # at the horizon, where P[0] = 0
        total = 0j
        for i in range(7):
            j = n - i
            if j >= 0:
                total += S[i]*y[j]
                if i < 6:
                    total += Q[i + 1]*j*y[j]
                if i < 5:
                    total += P[i + 2]*j*(j - 1)*y[j]
        y[n + 1] = -total/((n + 1)*(P[1]*n + Q[0]))
    near = np.min(np.abs(zeros - plus))
    h, r = min(0.3*d/(1 + abs(K)/d), 0.5/x, 0.3*near), plus
    logarithm, steps = 0.0, 0
    k2 = (x - mu)*(x + mu)
    while True:
        value, slope = 0j, 0j
        for n in range(ORDER, 0, -1):
            value, slope = value*h + y[n], slope*h + n*y[n]
        value = value*h + y[0]
        size = abs(value) + abs(slope)
        value, slope, logarithm = value/size, slope/size, logarithm + np.log(size)
        r, steps = r + h, steps + 1
        if steps > 20000:
            return np.nan, steps
        a, P, Q, S = _polynomials(x, mu, a_, m, nu, A, r)
        if r*r*(k2 + (2*x*x - mu*mu)/r) > 60 + 2*abs(nu):
            v, good = _ingoing(P, Q, S)
            if good:
                E, Z = _flux(x, mu, a_, m, nu, U, r)
                D = r*r - r + a_*a_
                W = (E/(abs(a[0])*D))**2
                one = W*abs(v + Z)**2 - 1                  # the flux of the wave going in, times E/D^4
                both = W*np.conj(v + Z)*(slope + Z*value) - value
                return H*one/abs(both)**2*E/D**4*np.exp(-2*logarithm), steps
        z = r - plus
        near = np.min(np.abs(zeros - r))
        h = min(0.4*z, 3/x, 4*z*(z + d)/(abs(x*(r*r + a_*a_) - a_*m) + 1e-300))
        if z > 20:
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k2 + 2*x*x/r + abs(nu)/(r*r)) + 1/z)))
        h = min(h, 0.4*near)
        y[0], y[1] = value, slope
        for n in range(ORDER - 1):
            total = 0j
            for i in range(7):
                j = n - i
                if j >= 0:
                    total += S[i]*y[j] + Q[i]*(j + 1)*y[j + 1]
                    if i > 0:
                        total += P[i]*(j + 2)*(j + 1)*y[j + 2]
            y[n + 2] = -total/((n + 2)*(n + 1)*P[0])


@njit(cache=True, parallel=True)
def _waves(x, mu, a_, m, U, nu, A, zeros, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _wave(x[i], mu[i], a_[i], m[i], U[i], nu[i], A[i], zeros[i])


def _gamma(x, mu, a, m, U, nu):
    """Gamma for arrays."""
    x, mu, a, m, U, nu = (np.array(v, float).ravel() for v in np.broadcast_arrays(x, mu, a, m, U, nu))
    A = _quartic(x, mu, a, m, U, nu)[0]
    C = np.zeros((len(x), 4, 4), complex)                  # its eigenvalues are the zeros of A
    C[:, 1, 0] = C[:, 2, 1] = C[:, 3, 2] = 1
    C[:, :, 3] = -A[:, :4]/A[:, 4:]
    out = np.zeros((len(x), 2))
    _waves(x, mu, a, m, U, nu, A, np.linalg.eigvals(C), out)
    return out[:, 0]


def transmission(x, mu, spin_a, m, count):
    """Gamma, U and nu of the first `count` waves for one m; x may be an array. Three arrays of shape (len(x), count)."""
    x = np.atleast_1d(np.asarray(x, float))
    if not (mu > 0 and (x > mu).all() and 0 <= spin_a < 1 and m == int(m)):
        raise ValueError("need x > mu > 0, 0 <= spin_a < 1 and a whole number m")
    U, nu = separations(x, mu, spin_a, m, count)
    return _gamma(x[:, None], mu, spin_a/2, m, U, nu).reshape(U.shape), U, nu


# --- Emission ----------------------------------------------------------------
def wave_sum(x, mu, spin_a, small=1e-10):
    """(Q, J): sums of Gamma and m Gamma over all waves with the thermal factor, for all five spin states together."""
    x = np.atleast_1d(np.asarray(x, float))
    out, order = np.zeros((2, len(x))), np.argsort(x)
    restore = _one_thread()
    try:
        for part in np.array_split(order, -(-len(x)//20)):     # similar energies need similar numbers of waves
            out[:, part] = _wave_sum(x[part], mu, spin_a, small)
    finally:
        restore()
    return out[0], out[1]


def _wave_sum(x, mu, spin_a, small):
    heat, turn = kerr.temperature(spin_a), kerr.rotation(spin_a)
    peak = x*np.minimum(3, 1/max(turn, 1e-9))
    most = int(peak.max()) + 6                             # number of values of j prepared at first
    Q, J, active, l, known = np.zeros(len(x)), np.zeros(len(x)), np.arange(len(x)), 0, {}
    while len(active):
        part, spin = np.zeros(len(x)), np.zeros(len(x))
        for m in range(-l, l + 1):
            y = (x[active] - m*turn)/heat
            now = active[y < max(y.min(), 0) + 60]
            if not len(now):
                continue
            start = sum(min(2*i + 1, 5) for i in range(abs(m), min(l, 2))) + 5*max(0, l - max(abs(m), 2))
            ranks = np.arange(start, start + min(2*l + 1, 5))
            if m not in known or ranks[-1] >= known[m][0].shape[1]:
                known[m] = separations(x, mu, spin_a, m, 5*max(most - abs(m) + 1, l - abs(m) + 4))
            U, nu = known[m]
            G = _gamma(x[now, None], mu, spin_a/2, m, U[now][:, ranks], nu[now][:, ranks]).reshape(len(now), -1).sum(1)
            if np.isnan(G).any():
                raise ArithmeticError("a wave gave no result")
            term = G/np.expm1(np.clip((x[now] - m*turn)/heat, None, 700))
            part[now] += term
            spin[now] += m*term
        Q += part
        J += spin
        active = active[~((part[active] <= small*Q[active]) & (l > peak[active] + 2))]
        l += 1
    return Q, J


def losses(mu, spin_a, nodes=10, small=1e-6):
    """Page's (f, g) for one spin state, the mean of the five."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    total, low, top = np.zeros(2), mu, max(mu + 0.5, 4*kerr.rotation(spin_a))
    while True:
        limits = kerr._panels(2, spin_a, low, top)
        half = np.diff(limits)/2
        x, weight = (limits[:-1, None] + half[:, None]*(t + 1)).ravel(), (half[:, None]*w).ravel()
        if low == mu:                                      # more points near the threshold, (5845)
            v, w3 = np.polynomial.legendre.leggauss(4*nodes)
            v = (v + 1)/2
            x = np.concatenate([np.maximum(mu + 2*half[0]*v**3, mu*(1 + 1e-7)), x[nodes:]])
            weight = np.concatenate([3*half[0]*w3*v*v, weight[nodes:]])
        Q, J = wave_sum(x, mu, spin_a, small/100)
        more = np.array([np.sum(weight*x*Q), np.sum(weight*J)])
        total += more
        if low > mu and more[0] < small*total[0]:
            break
        low, top = top, top + 0.7
    return total[0]/(40*np.pi), total[1]/(20*np.pi*spin_a) if spin_a else np.nan
