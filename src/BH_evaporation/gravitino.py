"""Spin 3/2 with mass around holes at rest.

Units: r_s = 2GM/c^2 = 1, x = r_s E/(hbar c), mu = r_s m c/hbar.
A wave is given by j = 1/2, 3/2, ..., sign = +1 or -1 (the parity, kappa = sign (j + 1/2)) and kind:
kind 1 is the long wave, which becomes a massless wave of spin 1/2 for mu = 0, and kind 3 the one that becomes a massless wave of spin 3/2.
For j = 1/2 only kind 1 exists.
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange
from scipy.interpolate import BarycentricInterpolator

ORDER = 45                                                 # order of the Taylor series


def separation(kind, x, mu, kappa):
    """e = u - x of (5983), from the product of the two solutions where a difference would lose digits."""
    b, L = 2*x - kappa*mu, 1.5*mu*mu*(kappa*kappa - 1)
    root = np.sqrt(b*b + 2*L)
    large, small = (abs(b) + root)/2, L/(abs(b) + root)
    return np.where(kind == 3, np.where(b > 0, small, large), np.where(b > 0, -large, -small))


@njit(cache=True)
def _polynomials(x, mu, kappa, e, r):
    """A and the coefficients P, Q, S of (5985) in powers of t = rho - r."""
    a = np.zeros(6, np.complex128)
    a[0], a[1], a[2], a[3] = mu - 1j*kappa*(kappa*kappa - 1), -2*e*kappa, 2j*mu*e, mu**3
    for i in range(3):                                     # shift the cubic to r
        for j in range(2, i - 1, -1):
            a[j] += r*a[j + 1]
    d1 = np.array([a[1], 2*a[2], 3*a[3], 0, 0, 0])
    d2 = np.array([2*a[2], 6*a[3], 0, 0, 0, 0])
    k2 = (x - mu)*(x + mu)
    D = np.array([r*(r - 1), 2*r - 1, 1])
    B = np.array([5*(r - 0.5) - 2j*x*r, 5 - 2j*x])
    V = np.array([k2*r*r + x*x*r - 3j*x*r - 2.5j*x + 4 - kappa*kappa, 2*k2*r + x*x - 3j*x, k2 + 0j])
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
def _flux(x, mu, kappa, e, r, A):
    """E and Z of (5986), and |A|^2."""
    D, half, m = r*(r - 1), r - 0.5, mu*mu*r*r + kappa*kappa
    E = 4*x*x*r**4 + half*half - D*m
    dE = 16*x*x*r**3 + 2*half - 2*half*m - 2*D*mu*mu*r
    alpha = x*r*r/D + (2*(x + e)*D - 2*x*r*r*m)/E
    Z = 1.5/D + 3/r - 0.5*dE/E - 1j*x/(r - 1) - 1j*alpha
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
def _wave(x, mu, kappa, e, zeros):
    """Gamma of (5987) and the number of steps."""
    y = np.zeros(ORDER + 2, np.complex128)
    a, P, Q, S = _polynomials(x, mu, kappa, e, 1.0)
    H = (4*x*x + 0.25)*(4*x*x + 2.25)/abs(a[0])**2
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
    near = np.min(np.abs(zeros - 1))
    h, r = min(0.3/(1 + x/2), 0.5/x, 0.3*near), 1.0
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
        a, P, Q, S = _polynomials(x, mu, kappa, e, r)
        if r*r*(k2 + (2*x*x - mu*mu)/r) > 60 + 2*kappa*kappa:
            v, good = _ingoing(P, Q, S)
            if good:
                E, Z, AA = _flux(x, mu, kappa, e, r, a[0])
                D = r*(r - 1)
                W = E*E/(AA*D)
                one = W*abs(v + Z)**2 - 1                  # the flux (5986) of the wave going in, times E/D^3
                both = W*np.conj(v + Z)*(slope + Z*value) - value
                return H*one/abs(both)**2*E/D**3*np.exp(-2*logarithm), steps
        z = r - 1
        near = np.min(np.abs(zeros - r))
        h = min(0.4*z, 3/x, 4*z/(r*x))
        if z > 20:
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k2 + 2*x*x/r + kappa*kappa/(r*r)) + 1/z)))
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
def _waves(x, mu, kappa, e, zeros, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _wave(x[i], mu[i], kappa[i], e[i], zeros[i])


def transmission(kind, x, mu, j, sign):
    """Gamma of (5987). kind is 1 (long) or 3, sign is +1 or -1; any argument may be an array."""
    kind, x, mu, j, sign = np.broadcast_arrays(*(np.asarray(v, float) for v in (kind, x, mu, j, sign)))
    if not (np.isin(kind, (1, 3)).all() and np.isin(sign, (1, -1)).all() and (mu > 0).all() and (x > mu).all()
            and (j >= kind/2).all() and (j % 1 == 0.5).all()):
        raise ValueError("need kind 1 or 3, sign 1 or -1, x > mu > 0 and j = kind/2, kind/2 + 1, ...")
    shape = x.shape
    kind, x, mu, j, sign = (np.array(v).ravel() for v in (kind, x, mu, j, sign))
    kappa = sign*(j + 0.5)
    e = separation(kind, x, mu, kappa)
    C = np.zeros((len(x), 3, 3), complex)                  # its eigenvalues are the zeros of A: no step may come close to one
    C[:, 1, 0] = C[:, 2, 1] = 1
    C[:, 0, 2], C[:, 1, 2], C[:, 2, 2] = -(mu - 1j*kappa*(kappa*kappa - 1))/mu**3, 2*e*kappa/mu**3, -2j*e/mu**2
    out = np.zeros((len(x), 2))
    _waves(x, mu, kappa, e, np.linalg.eigvals(C), out)
    return out[:, 0].reshape(shape)[()]


# --- Emission of a hole at rest ---------------------------------------------
Z_MAX = 45.0                                               # a particle this heavy is not emitted (e^-45)


def wave_sums(x, mu, small=1e-11):
    """Sum of (2 j + 1) Gamma over all waves of kind 1 and of kind 3: shape (2, len(x))."""
    x, total = np.atleast_1d(np.asarray(x, float)), []
    for kind in (1, 3):
        part, active, j = np.zeros(len(x)), np.arange(len(x)), kind/2
        while len(active):
            term = (2*j + 1)*(transmission(kind, x[active], mu, j, 1) + transmission(kind, x[active], mu, j, -1))
            if np.isnan(term).any():
                raise ArithmeticError("a wave gave no result")
            part[active] += term
            active = active[(term > small*part[active]) | (j <= 3*x[active] + 1)]
            j += 1
        total.append(part)
    return np.array(total)


def powers(mu, nodes=40):
    """The two parts of f for one spin state (mean of the four): kind 1 and kind 3. Their sum is f."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    s, total = (t + 1)/2, np.zeros(2)
    for a, b in ((0, 0.25), (0.25, 1), (1, 3.5)):
        p = 3 if a == 0 else 1                             # more points near the threshold, (5845)
        x = np.maximum(mu + a + (b - a)*s**p, mu*(1 + 1e-7))
        total += (w*(b - a)/2*p*s**(p - 1)*x/(np.exp(4*np.pi*x) + 1)*wave_sums(x, mu)).sum(1)
    return total/(32*np.pi)


@lru_cache(maxsize=None)
def _curve(nodes=60):
    z = Z_MAX*(1 + np.cos(np.pi*np.arange(nodes)/(nodes - 1)))/2
    return BarycentricInterpolator(z, np.log([powers(max(v, 0.05)/(4*np.pi)).sum() for v in z]))


def state_power(z):
    """f of one of the four spin states for z = mc^2/kT, in units of hbar c^6/(G M)^2."""
    z = np.asarray(z, float)
    return np.where(z < Z_MAX, np.exp(_curve()(np.minimum(z, Z_MAX))), 0.0)
