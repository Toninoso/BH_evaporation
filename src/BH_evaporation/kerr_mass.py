"""Particles with mass around rotating holes.

Units: r_s = 2GM/c^2 = 1, x = r_s E/(hbar c), mu = r_s m c/hbar, spin_a = a_*.
"""
import numpy as np
from numba import njit, prange

from .kerr import ORDER, _panels, _sum, rotation, separation, temperature
from .kerr import wave_sum as kerr_sum


@njit(cache=True)
def _slope(rho, x, mu, a, m, lam):
    """v = R'/R of the wave going in, for (5895), and whether its series in 1/rho is good enough."""
    k, K0, b = np.sqrt((x - mu)*(x + mu)), a*(a*x - m), a*a
    A = (1.0, -2.0, 1 + 2*b, -2*b, b*b)                    # Delta^2, Delta Delta' and the rest of (5880)
    B = (0.0, 2.0, -3.0, 1 + 2*b, -b)
    rest = (k*k, mu*mu, 2*x*K0 - lam - b*mu*mu, lam, K0*K0 - b*lam)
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
def _scalar(x, mu, a, m, lam):
    """Gamma of (5884) and the number of steps."""
    k = np.sqrt((x - mu)*(x + mu))
    d = np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K = plus*x - a*m
    less = mu*mu/(x + k)                                   # x - k without cancellation
    b0, b1, b2 = d - 2j*K, 2 - 2j*x - 2j*k*d, -2j*k        # (5882)
    c0 = -lam - (mu*plus)**2 - 1j*x - 1j*k*d + 2*K*less    # (5883)
    c1 = 2*x*less - mu*mu - 2j*k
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
            v, good = _slope(r, x, mu, a, m, lam)
            if good:                                       # (5895), with R'/R from (5881)
                front = -1j*K/(d*z) + 1j*(K - x*d)/(d*(z + d)) - 1j*k
                part = abs(slope + (front - np.conj(v))*value)**2*z*(z + d)
                return 4*K*abs(v.imag)/part*np.exp(-2*logarithm), steps
        D, D1 = z*(z + d), 2*z + d
        h = min(0.5*z, 4/x, 5*D/(abs((r*r + a*a)*x - a*m) + 1e-300))
        if z > 20:                                         # far away the true wave number is smaller than x
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k*k + 2*x*x/r + abs(lam)/(r*r)) + 1/z)))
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
def _scalar_all(x, mu, a, m, lam, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _scalar(x[i], mu[i], a[i], m[i], lam[i])


def scalar(x, mu, spin_a, ell, m):
    """Gamma of (5884) for spin 0; any argument may be an array. Negative if the rotation amplifies the wave."""
    x, mu, spin_a, ell, m = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, mu, spin_a, ell, m)))
    if not ((mu >= 0).all() and (x > mu).all() and (spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need x > mu >= 0 and 0 <= spin_a < 1")
    shape = x.shape
    x, mu, a, ell, m = (np.array(v).ravel() for v in (x, mu, spin_a/2, ell, m))
    k = np.sqrt((x - mu)*(x + mu))
    lam = np.array([separation(0, *v) for v in zip(a*k, ell, m)]) + (a*x)**2 - 2*a*m*x    # (5880)
    out = np.zeros((len(x), 2))
    _scalar_all(x, mu, a, m, lam, out)
    return out[:, 0].reshape(shape)[()]


# --- Spin 1/2 --------------------------------------------------------------
def dirac_separation(aw, am, j, m, sign=1, extra=20):
    """The angular eigenvalue lambda of (5887) for aw = a x and am = a mu, from the matrix (5889)."""
    if j < abs(m) or (j - abs(m)) % 1 != 0 or (2*j) % 2 != 1:
        raise ValueError("need j = |m|, |m| + 1, ... with j and m half-integers")
    if sign not in (1, -1):
        raise ValueError("sign must be 1 or -1")
    place = round(j - abs(m))
    size = place + extra + int(2*(abs(aw) + abs(am)))
    J = abs(m) + np.arange(size)
    N = J[1:]
    side = np.sqrt((N*N - m*m)*(N*N - 0.25)/(4*N*N - 1))/N                 # cos(theta), (5862)
    plus = np.diag(-m/(2*J*(J + 1))) + np.diag(side, 1) + np.diag(side, -1)
    minus = np.diag(m/(2*J*(J + 1))) + np.diag(side, 1) + np.diag(side, -1)
    E = np.diag(J + 0.5)
    mixed = E + aw*(plus @ E - E @ minus)                                  # sin(theta) = [cos, E]
    values = np.linalg.eigvalsh(np.block([[-am*plus, mixed], [mixed.T, am*minus]]))
    return values[size + place if sign == 1 else size - 1 - place]


@njit(cache=True)
def _incoming(rho, x, mu, a, m, lam):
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
        total = -n*c1 + (n - 1)*c2 - a*a*(n - 2)*c3 - 2j*K0*c2 + c1 - c2/2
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
def _spinor(x, mu, a, m, lam):
    """Gamma of (5892) and the number of steps."""
    k = np.sqrt((x - mu)*(x + mu))
    d = np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K, K1 = plus*x - a*m, 2*plus*x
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
            q, good = _incoming(r, x, mu, a, m, lam)
            if good:                                       # (5892)
                return (1 - D*abs(q)**2)/abs(f - D*g*np.conj(q))**2*np.exp(-2*logarithm), steps
        K0, K1 = (r*r + a*a)*x - a*m, 2*r*x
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
def _spinor_all(x, mu, a, m, lam, out):
    for i in prange(len(x)):
        out[i, 0], out[i, 1] = _spinor(x[i], mu[i], a[i], m[i], lam[i])


def spinor(x, mu, spin_a, j, m, sign=1):
    """Gamma of (5892) for spin 1/2; any argument may be an array. sign = 1 or -1 selects one of the two waves."""
    x, mu, spin_a, j, m, sign = np.broadcast_arrays(*(np.asarray(v, float) for v in (x, mu, spin_a, j, m, sign)))
    if not ((mu >= 0).all() and (x > mu).all() and (spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need x > mu >= 0 and 0 <= spin_a < 1")
    shape = x.shape
    x, mu, a, j, m, sign = (np.array(v).ravel() for v in (x, mu, spin_a/2, j, m, sign))
    lam = np.array([dirac_separation(*v) for v in zip(a*x, a*mu, j, m, sign)])
    out = np.zeros((len(x), 2))
    _spinor_all(x, mu, a, m, lam, out)
    return out[:, 0].reshape(shape)[()]


# --- Sums over all waves with mass -----------------------------------------
def _eigenvalues(s, mu, a, m, x, count):
    """lambda of (5880) or (5887) for one m, an array x and the first `count` ell. Shape (len(x), waves of one ell, count)."""
    first = max(abs(m), s)
    size = count + 20 + int(4*a*np.max(x))
    J = first + np.arange(size + 1.0)
    N = J[1:]
    side = np.sqrt((N*N - m*m)*(N*N - s*s)/(4*N*N - 1))/N
    cosine = np.diag(side, 1) + np.diag(side, -1)
    if s == 0:
        square = (cosine @ cosine)[:size, :size]
        k2 = a*a*(x - mu)*(x + mu)
        A = np.linalg.eigvalsh(np.diag(J[:size]*(J[:size] + 1)) - k2[:, None, None]*square)[:, :count]
        return (A + ((a*x)**2 - 2*a*m*x)[:, None])[:, None, :]
    tilt, E = np.diag(m/(2*J*(J + 1))), np.diag(J + 0.5)
    plus, minus = cosine - tilt, cosine + tilt
    mixed = E + (a*x)[:, None, None]*(plus @ E - E @ minus)
    full = np.empty((len(x), 2*len(J), 2*len(J)))
    full[:, :len(J), :len(J)], full[:, len(J):, len(J):] = -a*mu*plus, a*mu*minus
    full[:, :len(J), len(J):], full[:, len(J):, :len(J)] = mixed, np.swapaxes(mixed, 1, 2)
    values = np.linalg.eigvalsh(full)
    return np.stack([values[:, len(J):len(J) + count], values[:, len(J) - count:len(J)][:, ::-1]], 1)


def wave_sum(s, x, mu, spin_a, small=1e-10, nodes=40):
    """(Q, J) of (5896) for one spin state with mass; s = 0 or 0.5, x an array, mu and spin_a numbers."""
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
        lowest = np.maximum((X - ell*turn)/heat, 0)
        job, spare = [], []
        for m in np.arange(int(2*ell) + 1) - ell:
            y = (X - m*turn)/heat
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
            (_scalar_all if s == 0 else _spinor_all)(X1, np.full(len(X1), float(mu)), np.full(len(X1), a), M1, L1, out)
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


def losses(s, mu, spin_a, rule="exact", nodes=10, small=1e-8, quick=False):
    """(f, g) of (5897) for one spin state with mass mu.

    rule : "exact" solves the waves with their mass (s = 0 or 0.5).
           "cut" uses massless waves and drops the energies below the mass, as BlackHawk 3.0 does (any s).
    quick : for tables: good to about 1e-5, but several times faster. The far end of the integral is estimated.
    """
    if quick:
        nodes, small = 6, 1e-4
    if rule not in ("exact", "cut"):
        raise ValueError('rule must be "exact" or "cut"')
    t, w = np.polynomial.legendre.leggauss(nodes)
    t3, w3 = np.polynomial.legendre.leggauss(4*nodes)
    v = (t3 + 1)/2
    power = torque = 0.0
    before = turned = np.nan
    low, top, first = mu, max(mu + 1.0, 2.0, 4*rotation(spin_a)), True
    while True:
        limits = _panels(s, spin_a, low, top)
        half = np.diff(limits)/2
        x = (limits[:-1, None] + half[:, None]*(t + 1)).ravel()
        weight = (half[:, None]*w).ravel()
        if first:                                          # more points near the threshold, (5845)
            x = np.concatenate([low + 2*half[0]*v**3, x[nodes:]])
            weight = np.concatenate([half[0]*w3*3*v**2, weight[nodes:]])
        if rule == "exact":                                # Gamma hardly changes in the last millionth above the threshold
            Q, J = wave_sum(s, np.maximum(x, mu*(1 + 2e-6)), mu, spin_a, small/100, 24 if quick else 40)
        else:
            Q, J = kerr_sum(s, x, spin_a, small/100)
        more, turn = np.sum(weight*x*Q)/(2*np.pi), np.sum(weight*J)/(2*np.pi)
        power, torque = power + more, torque + turn
        if quick and abs(more) <= small*abs(power) and more < 0.5*before and turn < 0.5*turned:
            power += more/(before/more - 1)                # the pieces fall like a geometric series
            torque += turn/(turned/turn - 1) if turn else 0
            return power/4, torque/(2*spin_a) if spin_a else np.nan
        if not quick and not first and abs(more) <= small*abs(power):
            return power/4, torque/(2*spin_a) if spin_a else np.nan
        if not first:
            before, turned = more, turn
        low, top, first = top, top + 1.0, False
