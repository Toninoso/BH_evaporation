"""The W with its mass and its electric charge.

Units: r_s = 2GM/c^2 = 1, x = r_s E/(hbar c), mu = r_s m c/hbar, q = alpha c Z as in charge.py. Holes at rest are solved exactly.
Each ell >= 1 has one odd wave and two even ones, which the charge mixes, (6022). ell = 0 has one even wave.
We solve alpha = rho a, beta = rho b and gamma = c of (6020), in this order. The odd wave obeys the equation of gamma alone.
"""
from functools import lru_cache

import numpy as np
from numba import njit, prange

from . import charge, kerr, kerr_proca
from .kerr import _panels, rotation, temperature

ORDER = 45                                                 # order of the Taylor series


@njit(cache=True)
def _around(p, z):
    """The polynomial p(rho) in powers of rho - z."""
    p = p.copy()
    for i in range(len(p) - 1):
        for j in range(len(p) - 2, i - 1, -1):
            p[j] += z*p[j + 1]
    return p


@njit(cache=True)
def _polynomials(x, mu, L, q, odd):
    """The coefficients of (6022) times rho^4: of the second derivative, U, H, (rho - 1)^2 and rho (rho - 1)."""
    P = np.array([0.0, 0.0, 1.0, -2.0, 1.0])
    U = np.array([0.0, L, q*q - L, mu*mu - 2*x*q, (x - mu)*(x + mu)])
    H = np.array([0.0, -q, 2*q - x, 0.0, 0.0])
    S = np.array([1.0, -2.0, 1.0, 0.0, 0.0])
    if odd:                                                # no coupling
        H, S = 0*H, 0*S
    return P, U, H, S, np.array([0.0, -1.0, 1.0, 0.0, 0.0])


@njit(cache=True)
def _start(x, mu, L, q, z):
    """alpha, beta, gamma and their slopes at rho = 1 + z for the two even waves (6023), from the four equations (6021)."""
    p = -1j*(x - q)
    M = np.zeros((6, 4, 4), np.complex128)                 # rho^2 (rho - 1) y' = M y for y = (a, b, c, E), powers of rho
    M[3, 0, 1], M[2, 0, 1], M[3, 0, 3], M[2, 0, 3] = -1j*x, 1j*q, -1, 1
    M[1, 1, 2], M[0, 1, 2], M[3, 1, 0], M[2, 1, 0], M[2, 1, 1], M[1, 1, 1] = L, -L, -1j*x, 1j*q, -2, 2
    if L > 0:
        M[5, 2, 1], M[5, 2, 3], M[4, 2, 3], M[3, 2, 0], M[3, 2, 1] = mu*mu/L, -1j*x/L, 1j*q/L, -1j*q/L, 1
    M[2, 3, 3], M[1, 3, 3], M[1, 3, 2], M[0, 3, 2] = -2, 2, -1j*L*x, 1j*L*q
    M[1, 3, 0], M[3, 3, 0], M[1, 3, 1] = -L, -mu*mu, 1j*q
    for i in range(5):                                     # now in powers of rho - 1
        for j in range(4, i - 1, -1):
            M[j] += M[j + 1]
    y = np.zeros((ORDER, 4, 2), np.complex128)
    y[0, 2, 0], y[0, 3, 0] = 1, L
    y[0, 0, 1], y[0, 1, 1], y[0, 3, 1] = 1, 1, -(mu*mu + L - 1j*q)/p
    for n in range(1, ORDER):
        right = -2*(p + n - 1)*y[n - 1]
        for j in range(1, min(n, 5) + 1):
            right += M[j] @ y[n - j]
        if n > 1:
            right -= (p + n - 2)*y[n - 2]
        y[n] = np.linalg.solve((p + n)*np.eye(4) - M[0], right)
    v, dv = np.zeros((4, 2), np.complex128), np.zeros((4, 2), np.complex128)
    for n in range(ORDER - 1, -1, -1):
        v, dv = v*z + y[n], dv*z + (p + n)*y[n]
    dv /= z
    value, slope = v[:3].copy(), dv[:3].copy()
    for i in range(2):                                     # alpha = rho a, beta = rho b
        value[i], slope[i] = (1 + z)*v[i], (1 + z)*dv[i] + v[i]
    return value, slope


@njit(cache=True)
def _start_odd(x, mu, L, q, z):
    P, U, _, _, D = _polynomials(x, mu, L, q, True)
    P, U, D = _around(P, 1.0), _around(U, 1.0), _around(D, 1.0)
    p, y = -1j*(x - q), np.zeros(ORDER, np.complex128)
    y[0] = 1
    for n in range(1, ORDER):
        total = 0j
        for i in range(1, min(n, 4) + 1):
            e = p + n - i
            total += y[n - i]*(U[i] + (P[i + 2]*e*(e - 1) if i < 3 else 0) + (D[i + 1]*e if i < 4 else 0))
        y[n] = -total/((p + n)**2 - p*p)
    value, slope = np.zeros((3, 2), np.complex128), np.zeros((3, 2), np.complex128)
    for n in range(ORDER - 1, -1, -1):
        value[2, 1], slope[2, 1] = value[2, 1]*z + y[n], slope[2, 1]*z + (p + n)*y[n]
    return value, slope/z


@njit(cache=True)
def _far(rho, x, mu, L, q, odd):
    """The matrix V of (6024): y' = V y for every wave going in, and whether it is good enough.

    V = -i sqrt(U)/f + X. X follows from a Taylor series around rho; every round costs one term and makes X more accurate.
    """
    N = 20
    P, U, H, S, D = _polynomials(x, mu, L, q, odd)
    P, U, H, S, D = _around(P, rho), _around(U, rho), _around(H, rho), _around(S, rho), _around(D, rho)
    part, w, root = np.zeros((4, N)), np.zeros(N), np.zeros(N)
    for row, p in enumerate((U, H, S, D)):                 # divided by P
        for n in range(N):
            part[row, n] = p[n] if n < 5 else 0.0
            for j in range(1, min(n, 4) + 1):
                part[row, n] -= P[j]*part[row, n - j]
            part[row, n] /= P[0]
    u, h, s, d = part
    if u[0] <= 0:
        return np.zeros((3, 3), np.complex128), False
    root[0] = np.sqrt(u[0])
    w[0] = 1/root[0]
    for n in range(1, N):                                  # sqrt(u) and 1/sqrt(u)
        root[n] = u[n]
        for i in range(1, n):
            root[n] -= root[i]*root[n - i]
        root[n] /= 2*root[0]
        for i in range(1, n + 1):
            w[n] -= root[i]*w[n - i]
        w[n] /= root[0]
    rest = np.zeros((N, 3, 3), np.complex128)
    for n in range(N):
        rest[n, 0, 1], rest[n, 1, 0], rest[n, 1, 1], rest[n, 1, 2], rest[n, 2, 1] = 1j*h[n], 1j*h[n], -2*s[n], 2*L*s[n], 2*d[n]
        for i in range(3):
            rest[n, i, i] -= 1j*(n + 1)*root[n + 1] if n < N - 1 else 0.0
        for i in range(n + 1):
            rest[n, 2, 2] -= 1j*d[i]*root[n - i]
    X, size = np.zeros((N, 3, 3), np.complex128), 1e300
    for turn in range(N - 1):
        top, new = N - 1 - turn, np.zeros((N, 3, 3), np.complex128)
        total = rest.copy()
        for n in range(top):
            total[n] += (n + 1)*X[n + 1]
            for i in range(n + 1):
                for j in range(3):                         # written out: faster than @ for such small matrices
                    for k in range(3):
                        total[n, j, k] += X[i, j, 0]*X[n - i, 0, k] + X[i, j, 1]*X[n - i, 1, k] + X[i, j, 2]*X[n - i, 2, k]
                    total[n, 2, j] += d[i]*X[n - i, 2, j]
        for n in range(top):
            for i in range(n + 1):
                for j in range(3):
                    for k in range(3):
                        new[n, j, k] -= 0.5j*w[i]*total[n - i, j, k]
        step = np.abs(new[0] - X[0]).max()/root[0]
        if step > size and turn > 3:
            break
        X, size = new, step
        if step < 1e-16:
            break
    V = X[0].copy()
    for i in range(3):
        V[i, i] -= 1j*root[0]
    return V, size < 3e-14


@njit(cache=True)
def _current(rho, x, L, q, left, dleft, right, dright):
    """The conserved current (6025) between every pair of columns."""
    f, W, parts = 1 - 1/rho, x - q/rho, []
    for y, dy in ((left, dleft), (right, dright)):
        v = np.zeros((4, y.shape[1]), np.complex128)       # a, rho^2 E, c, L G
        v[0], v[2] = y[0]/rho, y[2]
        v[1] = rho*(-1j*W*y[1]/f - dy[0] + v[0])
        v[3] = L*(f*dy[2] - y[1]/rho)
        parts.append(v)
    out = np.zeros((left.shape[1], right.shape[1]), np.complex128)
    for i in range(left.shape[1]):
        for j in range(right.shape[1]):
            u, v = np.conj(parts[0][:, i]), parts[1][:, j]
            out[i, j] = (u[0]*v[1] + u[2]*v[3] - u[1]*v[0] - u[3]*v[2])/2j
    return out


@njit(cache=True)
def _wave(x, mu, ell, q, odd):
    """Gamma of (6026): of the odd wave, or the sum for the even ones. Also the number of steps."""
    L, kappa, k2 = ell*(ell + 1.0), x - q, (x - mu)*(x + mu)
    if kappa == 0:
        return 0.0, 0
    waves = 1 if odd or ell == 0 else 2
    z = min(0.3/(1 + abs(kappa)/2), 0.4/x)
    y, dy = _start_odd(x, mu, L, q, z) if odd else _start(x, mu, L, q, z)
    logarithm, steps = 0.0, 0
    P0, U0, H0, S0, D0 = _polynomials(x, mu, L, q, odd)
    Y = np.zeros((ORDER + 1, 3, 2), np.complex128)
    while True:
        rho = 1 + z
        far = k2 + abs(2*x*x - mu*mu - 2*x*q)/rho
        if rho*rho*far > 60 + 4*L:
            V, good = _far(rho, x, mu, L, q, odd)
            if good:
                break
        if steps == 20000:
            return np.nan, steps
        h = min(0.4*z, 3/np.sqrt((x - q/rho)**2*(rho/z)**2 + (L/(rho*rho) + mu*mu)*rho/z))
        if z > 20:                                         # far away the true wave number is smaller than x
            h = max(h, min(0.3*z, 2.5/(np.sqrt(far + L/(rho*rho)) + 1/z)))
        P, U, H, S, D = _around(P0, rho), _around(U0, rho), _around(H0, rho), _around(S0, rho), _around(D0, rho)
        Y[0], Y[1] = y, h*dy                               # the terms of the series times h^n
        for n in range(ORDER - 1):
            for col in range(2 - waves, 2):
                t0, t1, t2, power = 0j, 0j, 0j, 1.0
                for i in range(min(n, 4) + 1):
                    j = n - i
                    a, b, c = Y[j, 0, col], Y[j, 1, col], Y[j, 2, col]
                    g = power*h*h
                    t0 += g*(U[i]*a + 1j*H[i]*b)
                    t1 += g*((U[i] - 2*S[i])*b + 1j*H[i]*a + 2*L*S[i]*c)
                    t2 += g*(U[i]*c + 2*D[i]*b) + power*h*D[i]*(j + 1)*Y[j + 1, 2, col]
                    if i:
                        g = power*P[i]*(j + 2)*(j + 1)
                        t0, t1, t2 = t0 + g*Y[j + 2, 0, col], t1 + g*Y[j + 2, 1, col], t2 + g*Y[j + 2, 2, col]
                    power *= h
                g = -1/((n + 2)*(n + 1)*P[0])
                Y[n + 2, 0, col], Y[n + 2, 1, col], Y[n + 2, 2, col] = g*t0, g*t1, g*t2
        y, dy = np.zeros((3, 2), np.complex128), np.zeros((3, 2), np.complex128)
        for n in range(ORDER, -1, -1):
            y, dy = y + Y[n], dy + n*Y[n]
        size = np.abs(y).max() + np.abs(dy).max()/(h*x)    # keep the numbers near 1
        y, dy, logarithm = y/size, dy/(h*size), logarithm + np.log(size)
        z, steps = z + h, steps + 1
    # The waves going in that obey the condition (6019)
    f, W = 1 - 1/rho, x - q/rho
    row = rho*V[1]
    row[0], row[1], row[2] = row[0] + 1j*W*rho/f, row[1] + 1, row[2] - L
    B = np.zeros((3, 2), np.complex128)
    if odd:
        B[2, 0] = 1
        horizon = np.array([[-L*kappa + 0j]])
    else:
        B[0, 0], B[1, 0], B[2, 1], B[1, 1] = 1, -row[0]/row[1], 1, -row[2]/row[1]
        horizon = -np.array([[L*kappa + 0j, -1j*L], [1j*L, (mu*mu + L)/kappa + 0j]])[2 - waves:, 2 - waves:].copy()
    B, y, dy = B[:, :waves].copy(), y[:, 2 - waves:].copy(), dy[:, 2 - waves:].copy()
    dB = V @ B
    mixed = np.linalg.inv(_current(rho, x, L, q, B, dB, y, dy))
    total = np.conj(mixed.T) @ horizon @ mixed @ _current(rho, x, L, q, B, dB, B, dB)
    return np.real(np.trace(total))*np.exp(-2*logarithm), steps


@njit(cache=True, parallel=True)
def _waves(x, mu, ell, q, odd, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _wave(x[i], mu[i], ell[i], q[i], odd[i])


def transmission(part, x, mu, ell, q):
    """Gamma of (6026). part 0: the odd wave; 1: the sum of the even ones. Any argument may be an array. Negative if the charge amplifies the wave."""
    part, x, mu, ell, q = np.broadcast_arrays(*(np.asarray(v, float) for v in (part, x, mu, ell, q)))
    if not (np.isin(part, (0, 1)).all() and (mu > 0).all() and (x > mu).all() and (ell >= 1 - part).all()):
        raise ValueError("need part 0 or 1, x > mu > 0 and ell >= 1 (ell >= 0 for part 1)")
    shape = x.shape
    part, x, mu, ell, q = (np.array(v).ravel() for v in (part, x, mu, ell, q))
    out = np.zeros((len(x), 2))
    _waves(x, mu, ell, q, part == 0, out)
    return out[:, 0].reshape(shape)[()]


# --- Emission ----------------------------------------------------------------
def wave_sum(x, mu, q, small=1e-10):
    """Q of (6014) for a hole at rest, summed over the three spin states of a W with charge; x is an array."""
    x = np.atleast_1d(np.asarray(x, float))
    total, active, ell = np.zeros(len(x)), np.arange(len(x)), 0
    while len(active):
        X = x[active]
        term = transmission(1, X, mu, ell, q) + (transmission(0, X, mu, ell, q) if ell else 0)
        if np.isnan(term).any():
            raise ArithmeticError("a wave gave no result: the energy is too close to the mass")
        term *= 2*ell + 1
        total[active] += term
        active = active[(abs(term) > small*abs(total[active])) | (ell <= 3*X + 1)]
        ell += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return total/np.expm1(np.minimum(4*np.pi*(x - q), 700))


def light(x, spin_a, ell, m, q):
    """Gamma of one of the two waves of spin 1 without mass but with charge, rotating hole: (6027)."""
    x, spin_a, ell, m, q = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, spin_a, ell, m, q)))
    shape = x.shape
    x, a, ell, m, q = (np.array(v).ravel() for v in (x, spin_a/2, ell, m, q))
    lam = np.array([kerr.coupling(1, *v) for v in zip(a*x, ell, m)])
    out = np.zeros(len(x))
    _light_all(x, a, m, lam, q, out)
    return out.reshape(shape)[()]


@njit(cache=True, parallel=True)
def _light_all(x, a, m, lam, q, out):
    for i in prange(len(x)):
        out[i] = _light(x[i], a[i], m[i], lam[i], q[i])


@njit(cache=True)
def _light(x, a, m, lam, q):
    """kerr._solve for s = 1 with K of (6013) and the additional number -2 i q of (6027)."""
    d = np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K = plus*(x - q) - a*m
    b0, b1, b2 = -2j*K, -4j*x*plus + 2j*q, -2j*x
    c0, c1 = -(lam + 2) + 2j*x*plus - 1j*q, 2j*x
    if K == 0:
        return 0.0
    y = np.zeros(ORDER + 2, np.complex128)
    y[0] = 1
    for n in range(ORDER):                                 # at the horizon
        y[n + 1] = -((n*(n - 1) + b1*n + c0)*y[n] + ((b2*(n - 1) + c1)*y[n - 1] if n else 0))/((n + 1)*(n*d + b0))
    z = min(0.3*d/(1 + abs(K)/d/2), 0.5/x)
    value, slope = kerr._sum(y, z)
    logarithm = 0.0
    for _ in range(20000):
        if x*z > 7:
            u, du, good = kerr._far(z, d, x, b0, b1, b2, c0, c1, 0j)
            v, dv, fine = kerr._far(z, d, x, b0, b1, b2, c0, c1, 2j*x)
            if good and fine:
                C = (value*dv - slope*v)/(u*dv - du*v)
                return x/K*np.exp(-2*(np.log(abs(C)) + logarithm - np.log(z)))
        r = plus + z
        D, D1 = z*(z + d), 2*z + d
        h = min(0.5*z, 4/x, 5*D/(abs((r*r + a*a)*x - a*m - q*r) + 1e-300))
        q0, q1, p0 = b0 + b1*z + b2*z*z, b1 + 2*b2*z, c0 + c1*z
        y[0], y[1] = value, slope
        for n in range(ORDER - 1):
            y[n + 2] = -((n + 1)*(n*D1 + q0)*y[n + 1] + (n*(n - 1) + q1*n + p0)*y[n]
                         + ((b2*(n - 1) + c1)*y[n - 1] if n else 0))/((n + 2)*(n + 1)*D)
        value, slope = kerr._sum(y, h)
        size = abs(value) + abs(slope)                     # keep the numbers near 1
        value, slope, logarithm = value/size, slope/size, logarithm + np.log(size)
        z += h
    return np.nan


# --- Rotating holes: an approximation --------------------------------------------
@lru_cache(maxsize=30000)
def _neutral(part, key, mu, spin_a, ell, m):
    """Without charge, for the energies in the bytes `key`: part 0 the odd wave, 1 the even waves, 2 spin 0, 3 lambda of spin 0."""
    x = np.frombuffer(key)
    if part == 3:
        a = spin_a/2
        k = np.sqrt((x - mu)*(x + mu))
        return np.array([kerr.separation(0, a*v, ell, m) for v in k]) + (a*x)**2 - 2*a*m*x
    if part == 2:
        return _scalar(x, mu, spin_a, ell, m, 0.0)
    if spin_a == 0:
        return transmission(part, x, mu, ell, 0.0)
    kinds = [0] if part == 0 else [1, 2] if ell else [2]
    found = kerr_proca.transmission(np.array(kinds)[:, None], x, mu, spin_a, ell, m)
    return np.where(np.isnan(found), 1.0, found).sum(0)    # no result only where Gamma is almost 1


def _scalar(x, mu, spin_a, ell, m, q):
    """charge.scalar for an array x, with lambda kept for the next q."""
    n, out = len(x), np.zeros((len(x), 2))
    charge._scalars_charge(x, np.full(n, float(mu)), np.full(n, spin_a/2), np.full(n, float(m)), _neutral(3, x.tobytes(), mu, spin_a, ell, m), np.full(n, float(q)), out)
    return out[:, 0]


def turning(part, x, mu, spin_a, ell, m, q):
    """Gamma of a W with charge around a rotating hole by the rule (6029): exact for q = 0 and for a_* = 0. x is an array."""
    x = np.array(x, float)
    key = x.tobytes()
    share = _scalar(x, mu, spin_a, ell, m, q)/_neutral(2, key, mu, spin_a, ell, m)
    rest = _scalar(x, mu, 0.0, ell, 0, q)/_neutral(2, key, mu, 0.0, ell, 0)
    return _neutral(part, key, mu, spin_a, ell, m)*share*transmission(part, x, mu, ell, q)/_neutral(part, key, mu, 0.0, ell, 0)/rest


def rotating_sum(x, mu, spin_a, q, small=1e-8):
    """(Q, J) of (6014) for a rotating hole, summed over the three spin states."""
    x, heat, turn = np.atleast_1d(np.asarray(x, float)), temperature(spin_a), rotation(spin_a)
    Q, J, active, ell = np.zeros(len(x)), np.zeros(len(x)), np.arange(len(x)), 0
    peak, reach = x*min(3, 1/max(turn, 1e-9)), 15 - np.log(small)
    while len(active):
        X, term, twist = x[active], np.zeros(len(active)), np.zeros(len(active))
        parts, key, lowest = ((0, 1) if ell else (1,)), X.tobytes(), np.maximum((X - ell*turn)/heat, 0)
        rest = [transmission(part, X, mu, ell, q)/_neutral(part, key, mu, 0.0, ell, 0) for part in parts]
        still = _scalar(X, mu, 0.0, ell, 0, q)/_neutral(2, key, mu, 0.0, ell, 0)
        for m in range(-ell, ell + 1):
            keep = np.flatnonzero((X - m*turn)/heat < lowest + reach)              # the others are too weak to matter
            if len(keep) == 0:
                continue
            some = X[keep]
            key = some.tobytes()
            gamma = sum(_neutral(part, key, mu, spin_a, ell, m)*r[keep] for part, r in zip(parts, rest))      # (6029)
            gamma = gamma*_scalar(some, mu, spin_a, ell, m, q)/_neutral(2, key, mu, spin_a, ell, m)/still[keep]
            now = gamma/np.expm1(np.minimum((some - q - m*turn)/heat, 700))
            term[keep] += now
            twist[keep] += m*now
        Q[active] += term
        J[active] += twist
        active = active[~((abs(term) <= small*abs(Q[active])) & (ell > peak[active] + 2))]
        ell += 1
    return Q, J


def light_emission(spin_a, q, nodes=8, small=1e-8):
    """(number, energy, angular momentum) per unit of time for one of the two states without mass, from (6027)."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    limits = _panels(1, spin_a, 1e-6, max(3.0, 6*rotation(spin_a)))
    half = np.diff(limits)/2
    x, weight = (limits[:-1, None] + half[:, None]*(t + 1)).ravel(), (half[:, None]*w).ravel()
    total, ell = np.zeros(3), 1
    while True:
        more = np.zeros(3)
        for m in range(-ell, ell + 1):
            y = (x - q - m*rotation(spin_a))/temperature(spin_a)
            some = y < 40
            if some.any():
                part = weight[some]*light(x[some], spin_a, ell, m, q)/np.expm1(y[some])/(2*np.pi)
                more += [part.sum(), (part*x[some]).sum(), m*part.sum()]
        total, ell = total + more, ell + 1
        if abs(more[1]) < small*abs(total[1]):
            return total


def emission(mu, spin_a, q, nodes=6, small=1e-6):
    """The mean of the three spin states of W+ (or W-): (number, energy, angular momentum) per unit of time as in charge.emission."""
    t, w = np.polynomial.legendre.leggauss(nodes)
    v, w3 = np.polynomial.legendre.leggauss(4*nodes)
    v, total, low, top = (v + 1)/2, np.zeros(3), mu, max(mu + 1.0, 2.0, 4*rotation(spin_a))
    while True:
        limits = _panels(1, spin_a, low, top)
        half = np.diff(limits)/2
        x, weight = (limits[:-1, None] + half[:, None]*(t + 1)).ravel(), (half[:, None]*w).ravel()
        if low == mu:                                      # more points near the threshold, (5845)
            x = np.concatenate([low + 2*half[0]*v**3, x[nodes:]])
            weight = np.concatenate([half[0]*w3*3*v**2, weight[nodes:]])
        x = np.maximum(x, mu*(1 + 2e-6))
        Q, J = rotating_sum(x, mu, spin_a, q, small/100) if spin_a else (wave_sum(x, mu, q, small/100), 0*x)
        more = np.array([np.sum(weight*Q), np.sum(weight*x*Q), np.sum(weight*J)])/(6*np.pi)
        total += more
        if low > mu and abs(more[1]) <= small*abs(total[1]):
            return total
        low, top = top, top + 1.0
