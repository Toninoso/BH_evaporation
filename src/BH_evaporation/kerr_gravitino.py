"""Spin 3/2 with mass around rotating holes.

Units as in kerr.py: r_s = 1, x = r_s E/(hbar c), mu = r_s m c/hbar, a = a_*/2.
For every half-integer m the waves are numbered 0, 1, 2, ... in the order of falling nu, (5992). Near a_* = 0 that is the order of j:
j = 1/2 has two waves (only for m = +-1/2), every other j has four.
Without rotation all waves of one j have the same nu, and they are numbered in the order of rising u.
Tested for mu >= 0.0125; for smaller masses digits are lost in the coefficients of A.
"""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit, prange

from . import kerr

ORDER = 45                                                 # order of the Taylor series
STATES = (1.5, 0.5, -0.5, -1.5)
_pool = ThreadPoolExecutor(4)


# --- The angular part --------------------------------------------------------
def _add_one(j, m, q, J):
    """The Clebsch-Gordan coefficient <j m, 1 q | J m+q>."""
    if abs(m) > j or abs(m + q) > J or J < 0:
        return 0.0
    if J == j + 1:
        d = (2*j + 1)*(2*j + 2)
        return np.sqrt({1: (j + m + 1)*(j + m + 2), 0: 2*(j - m + 1)*(j + m + 1), -1: (j - m + 1)*(j - m + 2)}[q]/d)
    if J == j:
        d = 2*j*(j + 1)
        return {1: -np.sqrt((j + m + 1)*(j - m)/d), 0: m*np.sqrt(2/d), -1: np.sqrt((j - m + 1)*(j + m)/d)}[q]
    d = 2*j*(2*j + 1)
    return {1: np.sqrt((j - m - 1)*(j - m)/d), 0: -np.sqrt(2*(j - m)*(j + m)/d), -1: np.sqrt((j + m - 1)*(j + m)/d)}[q]


@lru_cache(maxsize=None)
def _matrices(m, count):
    """s, j, and the matrices cos(theta), sin(theta) J_x and the ladder of (5991), for `count` values of j."""
    first = max(abs(m), 0.5)
    place = {}
    for s in STATES:
        for j in first + np.arange(count):
            if j >= abs(s):
                place[s, j] = len(place)
    cosine, sine, ladder = (np.zeros((len(place), len(place))) for _ in range(3))
    for (s, j), i in place.items():
        lift = {-1.5: np.sqrt(3)/2, -0.5: 1.0, 0.5: np.sqrt(3)/2, 1.5: 0.0}[s]     # J_x between s and s + 1
        for J in (j - 1, j, j + 1):
            front = np.sqrt((2*j + 1)/(2*J + 1))*_add_one(j, m, 0, J) if J >= abs(m) else 0.0
            if (s, J) in place:
                cosine[place[s, J], i] = front*_add_one(j, s, 0, J)
            if (s + 1, J) in place:
                k = place[s + 1, J]
                sine[k, i] = sine[i, k] = -np.sqrt(2)*lift*front*_add_one(j, s, 1, J)
        if (s + 1, j) in place:
            k = place[s + 1, j]
            ladder[k, i] = ladder[i, k] = lift*np.sqrt((j - s)*(j + s + 1))
    s, j = np.array(list(place)).T
    return s, j, (cosine + cosine.T)/2, sine, ladder


def _one_thread():
    """Many small matrices go faster when numpy's linear algebra (OpenBLAS) does not split each of them over all cores."""
    for path in (Path(np.__file__).parent.parent/"numpy.libs").glob("*openblas*"):
        try:
            library = ctypes.CDLL(str(path))
        except OSError:
            continue
        for ending in ("64_", ""):
            if hasattr(library, "scipy_openblas_set_num_threads" + ending):
                before = getattr(library, "scipy_openblas_get_num_threads" + ending)()
                getattr(library, "scipy_openblas_set_num_threads" + ending)(1)
                return lambda: getattr(library, "scipy_openblas_set_num_threads" + ending)(before)
    return lambda: None


def separations(x, mu, spin_a, m, count):
    """(u, nu) of the first `count` waves for one m and an array of energies x: two arrays of shape (len(x), count)."""
    x, a = np.atleast_1d(np.asarray(x, float)), spin_a/2
    size = count//4 + 9 + int(2*a*x.max())
    s, j, cosine, sine, ladder = _matrices(float(m), size)
    X = x[:, None, None]
    first = mu*ladder + X*np.diag(s*s) - a*mu*X*sine - a*mu*mu*(cosine*s)         # mu^2 K_1/i
    second = a*a*(X - mu)*(X + mu)*(cosine@cosine) + 2*a*X*(cosine*s) + 2*a*mu*sine - np.diag(j*(j + 1))
    mixed = 0.37*first - second                            # both have the same eigenvectors; a mixture separates equal values
    v = np.concatenate(list(_pool.map(lambda part: np.linalg.eigh(part)[1], np.array_split(mixed, min(len(x), 4)))))
    v = v[:, :, :count + 8]                                # the others are not needed
    u, nu = (np.sum(v*(M@v), 1) for M in (first, second))
    order = np.lexsort((u, -np.round(nu, 9)), 1)[:, :count]     # equal nu (no rotation): by rising u, so that the numbers are the same on every computer
    return np.take_along_axis(u, order, 1) - 1.25*x[:, None], np.take_along_axis(nu, order, 1)


def quartic(u, nu, x, mu, spin_a, m):
    """The left side of (5993), divided by the sum of the sizes of its terms: zero for a correct pair."""
    a = spin_a/2
    z, c = nu + 0.75 - a*a*x*x + 2*a*m*x, a*m - a*a*x
    terms = [16*u**4, -(16*mu**2 + 32*x*x - 40*mu**2*z)*u*u, -32*mu**2*(x*(z - 1) + 3*mu**2*c)*u, 9*mu**4*z*z,
             -8*mu**2*x*x*z, -16*mu**2*x*x, 16*x**4, -36*a*a*mu**6, 96*mu**4*x*c]
    return sum(terms)/sum(abs(v) for v in terms)


# --- The radial part ---------------------------------------------------------
def _constant(x, mu, a, m, L, u):
    """A_0 of (5994)."""
    e, q = u - x, 1 - L
    return mu + 4j*mu*(a*m - a*a*x) + 1j*(mu*mu*(x*q - 4*x - 7*u*q + 4*u) - 4*e*(u + x)**2)/(3*mu**3)


@njit(cache=True)
def _polynomials(x, mu, a_, m, L, e, a0, r):
    """A and the coefficients P, Q, S of (5985) with rotation, in powers of t = rho - r."""
    a = np.zeros(6, np.complex128)
    a[0], a[1], a[2], a[3] = a0, (1.5*mu*mu*(L - 1) - 2*e*(2*x + e))/mu, 2j*mu*e, mu**3
    for i in range(3):                                     # shift the cubic to r
        for j in range(2, i - 1, -1):
            a[j] += r*a[j + 1]
    d1 = np.array([a[1], 2*a[2], 3*a[3], 0, 0, 0])
    d2 = np.array([2*a[2], 6*a[3], 0, 0, 0, 0])
    k2 = (x - mu)*(x + mu)
    D = np.array([r*r - r + a_*a_, 2*r - 1, 1])
    B = np.array([5*(r - 0.5) - 2j*x*r + 2j*a_*m, 5 - 2j*x])
    V = np.array([k2*r*r + x*x*r - 3j*x*r - 2.5j*x + 4 - L + a_*x*(a_*x - 2*m), 2*k2*r + x*x - 3j*x, k2 + 0j])
    C = np.array([2*r - 1 + 1j*x*D[0], 2 + 1j*x*D[1], 1j*x*D[2]])
    C[:2] -= B
    P, Q, S = np.zeros(6, np.complex128), np.zeros(6, np.complex128), np.zeros(6, np.complex128)
    for i in range(6):
        for j in range(3):
            if i + j < 6:
                P[i + j] += a[i]*D[j]
                Q[i + j] -= D[j]*d1[i]
                S[i + j] += a[i]*V[j] + D[j]*d2[i] + C[j]*d1[i]
                if j < 2:
                    Q[i + j] += a[i]*B[j]
    return a, P, Q, S


@njit(cache=True)
def _flux(x, mu, a_, m, L, e, r, A):
    """E and Z of (5996), and |A|^2."""
    D, half, w, K = r*r - r + a_*a_, r - 0.5, mu*mu*r*r + L, x*(r*r + a_*a_) - a_*m
    E = 4*K*K + half*half - D*w
    dE = 16*K*x*r + 2*half - 2*half*w - 2*D*mu*mu*r
    N = 2*(x + e)*D - 2*K*w + 4*a_*a_*x - 2*a_*m
    Z = 3*half/D - 0.5*dE/E - 1j*((x*r - a_*m + K)/D + N/E)
    return E, Z, abs(A)**2


@njit(cache=True)
def _ingoing(P, Q, S):
    """v = y'/y of the wave going in, and whether it is good enough: v = -b/2 - i sqrt(c - b^2/4 + v'), as in (5910)."""
    N = 26
    b, base = np.zeros(N, np.complex128), np.zeros(N, np.complex128)
    for n in range(N):
        s, t = (Q[n], S[n]) if n < 6 else (0j, 0j)
        for i in range(1, min(n, 5) + 1):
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
def _wave(x, mu, a_, m, L, e, a0, zeros):
    """Gamma of (5987) and the number of steps."""
    y = np.zeros(ORDER + 2, np.complex128)
    d = np.sqrt((1 - 2*a_)*(1 + 2*a_))
    plus = (1 + d)/2
    K = x*plus - a_*m
    a, P, Q, S = _polynomials(x, mu, a_, m, L, e, a0, plus)
    P[0] = 0
    H = (4*K*K + d*d/4)*(4*K*K + 9*d*d/4)/abs(a[0])**2
    y[0] = 1
    for n in range(ORDER):                                 # at the horizon, where P[0] = 0
        total = 0j
        for i in range(6):
            j = n - i
            if j >= 0:
                total += S[i]*y[j]
                if i < 5:
                    total += Q[i + 1]*j*y[j]
                if i < 4:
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
        a, P, Q, S = _polynomials(x, mu, a_, m, L, e, a0, r)
        if r*r*(k2 + (2*x*x - mu*mu)/r) > 60 + 2*abs(L):
            v, good = _ingoing(P, Q, S)
            if good:
                E, Z, AA = _flux(x, mu, a_, m, L, e, r, a[0])
                D = r*r - r + a_*a_
                W = E*E/(AA*D)
                one = W*abs(v + Z)**2 - 1                  # the flux of the wave going in, times E/D^3
                both = W*np.conj(v + Z)*(slope + Z*value) - value
                return H*one/abs(both)**2*E/D**3*np.exp(-2*logarithm), steps
        z = r - plus
        near = np.min(np.abs(zeros - r))
        h = min(0.4*z, 3/x, 4*z*(z + d)/(abs(x*(r*r + a_*a_) - a_*m) + 1e-300))
        if z > 20:
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k2 + 2*x*x/r + abs(L)/(r*r)) + 1/z)))
        h = min(h, 0.4*near)
        y[0], y[1] = value, slope
        for n in range(ORDER - 1):
            total = 0j
            for i in range(6):
                j = n - i
                if j >= 0:
                    total += S[i]*y[j] + Q[i]*(j + 1)*y[j + 1]
                    if i > 0:
                        total += P[i]*(j + 2)*(j + 1)*y[j + 2]
            y[n + 2] = -total/((n + 2)*(n + 1)*P[0])


@njit(cache=True, parallel=True)
def _waves(x, mu, a_, m, L, e, a0, zeros, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _wave(x[i], mu[i], a_[i], m[i], L[i], e[i], a0[i], zeros[i])


def _gamma(x, mu, a, m, u, nu):
    """Gamma for arrays."""
    x, mu, a, m, u, nu = (np.array(v, float).ravel() for v in np.broadcast_arrays(x, mu, a, m, u, nu))
    L, e = 0.25 - nu + a*x*(a*x - 2*m), u - x
    a0 = _constant(x, mu, a, m, L, u)
    C = np.zeros((len(x), 3, 3), complex)                  # its eigenvalues are the zeros of A
    C[:, 1, 0] = C[:, 2, 1] = 1
    C[:, 0, 2], C[:, 1, 2], C[:, 2, 2] = -a0/mu**3, -(1.5*mu*mu*(L - 1) - 2*e*(2*x + e))/mu**4, -2j*e/mu**2
    out = np.zeros((len(x), 2))
    _waves(x, mu, a, m, L, e, a0, np.linalg.eigvals(C), out)
    return out[:, 0]


def transmission(x, mu, spin_a, m, count):
    """Gamma, u and nu of the first `count` waves for one m; x may be an array. Three arrays of shape (len(x), count)."""
    x = np.atleast_1d(np.asarray(x, float))
    if not (mu > 0 and (x > mu).all() and 0 <= spin_a < 1 and abs(m) % 1 == 0.5):
        raise ValueError("need x > mu > 0, 0 <= spin_a < 1 and m = +-1/2, +-3/2, ...")
    u, nu = separations(x, mu, spin_a, m, count)
    return _gamma(x[:, None], mu, spin_a/2, m, u, nu).reshape(u.shape), u, nu


# --- Emission ----------------------------------------------------------------
def wave_sum(x, mu, spin_a, small=1e-10):
    """(Q, J): sums of Gamma and m Gamma over all waves with the thermal factor, for all four spin states together."""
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
    Q, J, active, j, known = np.zeros(len(x)), np.zeros(len(x)), np.arange(len(x)), 0.5, {}
    while len(active):
        part, spin = np.zeros(len(x)), np.zeros(len(x))
        for m in np.arange(-j, j + 1):
            y = (x[active] - m*turn)/heat
            now = active[y < max(y.min(), 0) + 60]
            if not len(now):
                continue
            start = 0 if j == abs(m) else 4*int(j - abs(m)) - (2 if abs(m) == 0.5 else 0)
            ranks = np.arange(start, start + (2 if j == 0.5 else 4))
            if m not in known or ranks[-1] >= known[m][0].shape[1]:
                known[m] = separations(x, mu, spin_a, m, 4*max(int(most - abs(m)) + 1, int(j - abs(m)) + 4))
            u, nu = known[m]
            G = _gamma(x[now, None], mu, spin_a/2, m, u[now][:, ranks], nu[now][:, ranks]).reshape(len(now), -1).sum(1)
            if np.isnan(G).any():
                raise ArithmeticError("a wave gave no result")
            term = G/(np.exp(np.minimum((x[now] - m*turn)/heat, 700)) + 1)
            part[now] += term
            spin[now] += m*term
        Q += part
        J += spin
        active = active[~((part[active] <= small*Q[active]) & (j > peak[active] + 2))]
        j += 1
    return Q, J


def losses(mu, spin_a, nodes=10, small=1e-6):
    """Page's (f, g) for one spin state, the mean of the four."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    total, low, top = np.zeros(2), mu, max(mu + 0.5, 4*kerr.rotation(spin_a))
    while True:
        limits = kerr._panels(1.5, spin_a, low, top)
        half = np.diff(limits)/2
        x = limits[:-1, None] + half[:, None]*(t + 1)
        weight = half[:, None]*w
        if low == mu:                                      # more points near the threshold, (5845)
            x[0] = np.maximum(mu + 2*half[0]*((t + 1)/2)**3, mu*(1 + 1e-7))
            weight[0] = 3*half[0]*w*((t + 1)/2)**2
        Q, J = wave_sum(x.ravel(), mu, spin_a, small/100)
        more = np.array([np.sum(weight.ravel()*x.ravel()*Q), np.sum(weight.ravel()*J)])
        total += more
        if low > mu and more[0] < small*total[0]:
            break
        low, top = top, top + 0.7
    return total[0]/(32*np.pi), total[1]/(16*np.pi*spin_a) if spin_a else np.nan
