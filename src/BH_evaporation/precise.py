"""Precise greybody solver: Taylor series in arbitrary precision.

Works for every spin supplied by equations.coefficients.
"""
from collections import namedtuple
from math import ceil

from flint import acb, acb_series, arb, ctx

from .equations import coefficients

Result = namedtuple("Result", "Gamma Reflection error radius steps")
I2 = (0, 1)


def _expand(A, r0):
    """Taylor coefficients about r0 of P = (r-1) r^3 and B = sum A_k r^(4-k)."""
    cube = [r0**3, 3*r0**2, 3*r0, arb(1), arb(0)]
    P = [(r0 - 1)*cube[0]] + [(r0 - 1)*cube[j] + cube[j-1] for j in range(1, 5)]
    B = [[[acb(0), acb(0)], [acb(0), acb(0)]] for _ in range(5)]
    for k in range(5):
        binomial, m = 1, 4 - k
        for j in range(m + 1):
            factor = binomial * r0**(m - j)
            for p in I2:
                for w in I2:
                    B[j][p][w] += A[k][p][w] * factor
            binomial = binomial * (m - j) // (j + 1)
    return P, B


def _horizon_series(A, x, N):
    """Coefficients C_n of Y = z^(-ix) sum C_n z^n.                (5816)"""
    s = acb(0, -1) * x
    P, B = _expand(A, arb(1))
    a, b = [acb(1)], [(s - B[0][0][0]) / B[0][0][1]]
    for n in range(1, N + 1):
        ea = eb = acb(0)
        for j in range(1, min(n, 4) + 1):
            k = n - j
            p = P[j+1]*(k + s) if j < 4 else 0
            ea += (B[j][0][0] - p)*a[k] + B[j][0][1]*b[k]
            eb += B[j][1][0]*a[k] + (B[j][1][1] - p)*b[k]
        d = n + s
        m00, m01, m10, m11 = d - B[0][0][0], -B[0][0][1], -B[0][1][0], d - B[0][1][1]
        det = m00*m11 - m01*m10
        a.append((m11*ea - m01*eb) / det)
        b.append((m00*eb - m10*ea) / det)
    return a, b


def _step_series(A, r0, y, N):
    """Coefficients C_n of Y = sum C_n t^n about an ordinary point. (5818)"""
    P, B = _expand(A, r0)
    a, b = [y[0]], [y[1]]
    for n in range(1, N + 1):
        ea = eb = acb(0)
        for j in range(min(n - 1, 4) + 1):
            k = n - 1 - j
            p = P[j+1]*k if j < 4 else 0
            ea += (B[j][0][0] - p)*a[k] + B[j][0][1]*b[k]
            eb += B[j][1][0]*a[k] + (B[j][1][1] - p)*b[k]
        a.append(ea / (P[0]*n))
        b.append(eb / (P[0]*n))
    return a, b


def _sum(c, h):
    s = acb(0)
    for term in reversed(c):
        s = s*h + term
    return s


def _tail(series, h):
    return max(float((abs(c[-i]) * h**(len(c) - i)).mid()) for c in series for i in (1, 2))


def _flux(H, u, left, right):
    """left^dagger H(u) right."""
    s = acb(0)
    for p in I2:
        for w in I2:
            s += left[p].conjugate() * (H[0][p][w] + u*H[1][p][w]) * right[w]
    return s


def _wavenumber(A, r):
    """Local wavenumber k in d/d(rho*), as a float (0 inside a barrier)."""
    u = 1 / r
    M = [[sum(complex(A[k][p][w].mid()) * u**k for k in range(5)) for w in I2] for p in I2]
    square = -((M[0][0] - M[1][1])**2 / 4 + M[0][1]*M[1][0])
    return abs(square)**0.5, square.real > 0


def _outgoing_ratio(A, r, order):
    """g = Y2/Y1 of the outgoing wave at r by iterating (5822).

    Returns (g, size of the smallest correction).
    """
    old, ctx.cap = ctx.cap, order
    try:
        u = 1 / acb_series([acb(r), 1])
        M = [[acb_series([0]) for _ in I2] for _ in I2]
        for k in reversed(range(5)):
            for p in I2:
                for w in I2:
                    M[p][w] = M[p][w]*u + A[k][p][w]
        half, f = (M[0][0] - M[1][1]) / 2, 1 - u
        dg, best, previous = acb_series([0]), None, None
        for _ in range(order - 1):
            source = M[1][0] - dg
            root = (half*half + M[0][1]*source).sqrt()
            if root[0].imag.mid() < 0:
                root = -root
            g = source / (root + half)
            value = g[0]
            if previous is not None:
                change = abs(value - previous).mid()
                if best is None or change < best[1]:
                    best = (value, change)
                elif change > 1000*best[1]:
                    break
            previous, dg = value, f * g.derivative()
        return best
    finally:
        ctx.cap = old


def _solve(spin, x, mu, ell, sign, digits, reach):
    """One complete calculation at the current working precision."""
    A, H = coefficients(spin, x, mu, ell, sign, acb(0, 1))
    A = [[[acb(e) for e in row] for row in M] for M in A]
    H = [[[acb(e) for e in row] for row in M] for M in H]
    N = ceil(3.4 * digits) + 20
    tiny = 10.0**(-digits - 4)

    series, h = _horizon_series(A, x, N), arb(1)/2
    while _tail(series, h) > tiny:
        h = h * 3/4
    start = [series[0][0], series[1][0]]
    T = abs(_flux(H, arb(1), start, start))
    y, r, steps = [_sum(c, h) for c in series], 1 + h, 0

    target, order = reach * (1.3*digits + 6), int(1.5*digits) + 20
    while True:
        k, moving = _wavenumber(A, float(r))
        if moving and k*float(r) > target and float(r) > 2:
            found = _outgoing_ratio(A, r, order)
            if found and found[1] < arb(tiny) * abs(found[0]).mid():
                break
            target *= 1.3
        rf = float(r)
        h = arb(min((rf - 1)/2, 12*(rf - 1)/(rf*k + 1e-300)))
        series = _step_series(A, r, y, N)
        while True:
            new = [_sum(c, h) for c in series]
            size = max(float(abs(v).mid()) for v in new)
            if _tail(series, h) < tiny*size:
                break
            h = (h * 3/4).mid()
        # Drop the accumulated error balls: accuracy is judged by a second run.
        y = [acb(v.real.mid(), v.imag.mid()) for v in new]
        r, steps = (r + h).mid(), steps + 1

    out = [acb(1), found[0]]
    O = abs(_flux(H, 1/r, out, y))**2 / _flux(H, 1/r, out, out).real
    return T/(T + O), O/(T + O), float(r), steps


def _number(value):
    return value if isinstance(value, arb) else arb(value)


def transmission(spin, x, mu, ell, sign=1, digits=40, check=True):
    """Transmission and reflection of one partial wave.

    x, mu : pass strings such as "0.3" to have the exact decimal value;
            floats are taken as the binary number they are.
    check : repeat with 8 more digits and a 40% larger radius, and report
            the relative change of Gamma as the error (otherwise None).
    """
    if spin == 1.5:                                        # kerr_precise.py solves it
        from . import kerr_precise
        if float(mu) != 0:
            raise ValueError("spin 1.5 is available for massless fields only")
        G = kerr_precise.transmission(1.5, x, 0, ell, 0.5, digits)
        error = float(abs(G/kerr_precise.transmission(1.5, x, 0, ell, 0.5, digits + 8) - 1).mid()) if check else None
        return Result(G, (1 - G).mid(), error, None, None)
    old = ctx.prec
    try:
        ctx.prec = ceil(3.33 * (digits + 30))
        x, mu = _number(x), _number(mu)
        if not x > 0 or mu < 0 or x < mu:
            raise ValueError("need x > 0 and x >= mu >= 0")
        G, R, radius, steps = _solve(spin, x, mu, ell, sign, digits, 1.0)
        error = None
        if check:
            G2, R2, radius, steps = _solve(spin, x, mu, ell, sign, digits + 8, 1.4)
            error = float((abs(G/G2 - 1)).mid())
            G, R = G2, R2
        return Result(G.mid(), R.mid(), error, radius, steps)
    finally:
        ctx.prec = old
