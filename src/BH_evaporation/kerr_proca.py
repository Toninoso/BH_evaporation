"""Spin 1 with mass (W and Z) around rotating holes.

Units: r_s = 2GM/c^2 = 1, x = r_s E/(hbar c), mu = r_s m c/hbar, spin_a = a_*, a = a_*/2.
kind 0 "odd" and 1 "even" become waves of light for mu = 0, kind 2 "long" becomes a massless wave of spin 0.
"""
import warnings

import numpy as np
from numba import njit, prange

from .kerr import _panels, rotation, temperature
from .proca import KINDS, ORDER, _product


# --- The separation number nu -------------------------------------------------
@njit(cache=True)
def _massless(s, c, ell, m):
    """lambda of (5860) for spin s = 0 or -1."""
    first = max(abs(m), abs(s))
    place = int(round(ell - first))
    size = place + 12 + int(2*abs(c))
    cosine = np.zeros((size + 1, size + 1))
    for n in range(size + 1):
        L = first + n
        if L > 0:
            cosine[n, n] = -m*s/(L*(L + 1))
        if n:
            cosine[n, n - 1] = cosine[n - 1, n] = np.sqrt((L*L - m*m)*(L*L - s*s)/(4*L*L - 1))/L
    B = 2*c*s*cosine - c*c*np.dot(cosine, cosine)
    for n in range(size + 1):
        L = first + n
        B[n, n] += L*(L + 1) - s*(s + 1)
    return np.linalg.eigvalsh(B[:size, :size])[place] + c*c - 2*m*c


@njit(cache=True)
def _small_nu(value, x, mu, s):
    """nu of the longitudinal wave from lam = mu^2/nu^2 - sigma/nu, with sigma = x + s nu^2, and d nu/d lam."""
    nu = 2*mu*mu/(x + np.sqrt(max(x*x + 4*value*mu*mu, 0.0)))
    for _ in range(50):
        change = (((value + s*nu)*nu + x)*nu - mu*mu)/((2*value + 3*s*nu)*nu + x)
        nu -= change
        if abs(change) < 1e-16*abs(nu):
            break
    return nu, -nu*nu/((2*value + 3*s*nu)*nu + x)


@njit(cache=True)
def _angular(kind, y, x, mu, a, m, first, n, M, dM):
    """The matrix of (5914) and its derivative, n columns and n + 2 rows. y is p, nu or lam for kinds 0, 1, 2, see (5916)."""
    r, five, dfive = m - a*x, 0.0, 0.0
    if kind == 0:                                          # (5916): nu = p/(a r), everything divided by (a nu)^2
        e, w = (r/y)**2, a*r/y
        de, dw = -2*e/y, -w/y
        c, dc = x*w + y + (mu*w)**2, x*dw + 1 + 2*mu*mu*w*dw
        one, done, two, dtwo, three, dthree = e, de, -1.0, 0.0, -2*e*(x*w + y), -2*(de*(x*w + y) + e*(x*dw + 1))
        four, dfour = 2.0, 0.0
    elif kind == 2:
        nu, dnu = _small_nu(y, x, mu, a*r)
        c, dc, one, done, two, dtwo = y, 1.0, 1.0, 0.0, -(a*nu)**2, -2*a*a*nu*dnu
        three, dthree, four, dfour = 0.0, 0.0, 2*(a*nu)**2, 4*a*a*nu*dnu
        five, dfive = -2*a*a*(x*nu + a*r*nu**3), -2*a*a*(x + 3*a*r*nu*nu)*dnu
    else:                                                  # multiplied by nu^2
        t, dt, f = x + a*r*y*y, 2*a*r*y, y*y               # t = sigma
        c, dc = t/y + (mu/y)**2, dt/y - t/f - 2*mu*mu/(f*y)
        one, done, two, dtwo = f, 2*y, -a*a*f*f, -4*a*a*f*y
        three, dthree, four, dfour = -2*t*y, -2*(dt*y + t), 2*a*a*f*f, 8*a*a*f*y
    k2 = (x - mu)*(x + mu)*a*a
    M[:], dM[:] = 0, 0
    # cos^2 and cos sin^2 d/d(cos) couple j only with j - 2, j, j + 2
    for i in range(n):
        j = first + 2*i
        low = (j*j - m*m)/(4*j*j - 1) if j > 0 else 0.0
        high = ((j + 1)**2 - m*m)/(4*(j + 1)**2 - 1)
        up = np.sqrt(high*((j + 2)**2 - m*m)/(4*(j + 2)**2 - 1))
        down = np.sqrt(low*((j - 1)**2 - m*m)/(4*(j - 1)**2 - 1)) if i else 0.0
        g = -j*(j + 1) + 2*a*m*x - (a*x)**2 + c
        # G = (g + k2 cos^2) applied to column j, in rows i - 1, i, i + 1
        for row, G, dG in ((i - 1, k2*down, 0.0), (i, g + k2*(low + high), dc), (i + 1, k2*up, 0.0)):
            if row < 0 or row > n + 1:
                continue
            q = first + 2*row
            b_low = (q*q - m*m)/(4*q*q - 1) if q > 0 else 0.0
            b_high = ((q + 1)**2 - m*m)/(4*(q + 1)**2 - 1)
            b_up = np.sqrt(b_high*((q + 2)**2 - m*m)/(4*(q + 2)**2 - 1))
            b_down = np.sqrt(b_low*((q - 1)**2 - m*m)/(4*(q - 1)**2 - 1)) if row else 0.0
            M[row, i] += one*G + two*(b_low + b_high)*G
            dM[row, i] += done*G + one*dG + (dtwo*G + two*dG)*(b_low + b_high)
            if row > 0:
                M[row - 1, i] += two*b_down*G
                dM[row - 1, i] += b_down*(dtwo*G + two*dG)
            if row + 1 < n + 2:
                M[row + 1, i] += two*b_up*G
                dM[row + 1, i] += b_up*(dtwo*G + two*dG)
        inner = (j + 1)*low - j*high
        M[i, i] += three + four*inner + five*(low + high)
        dM[i, i] += dthree + dfour*inner + dfive*(low + high)
        if i:
            M[i - 1, i] += (four*(j + 1) + five)*down
            dM[i - 1, i] += (dfour*(j + 1) + dfive)*down
        M[i + 1, i] += (five - four*j)*up
        dM[i + 1, i] += (dfive - dfour*j)*up


@njit(cache=True)
def _separation(kind, x, mu, a, ell, m):
    """(y, last relative change, size of the last coefficients); y is p, nu or lam for kinds 0, 1, 2, see (5916)."""
    if kind == 2:                                          # starting values from the limits without mass, (5915)
        c = a*np.sqrt((x - mu)*(x + mu))
        y = _massless(0.0, c, ell, m) + (a*x)**2 - 2*a*m*x - (c*c - 2*m*c)
    else:
        lam = _massless(-1.0, a*x, ell, m)
        root = np.sqrt(max(lam*lam + 4*a*m*x - 4*(a*x)**2, 0.0))
        L = (lam + root)/2 if lam > 0 else (lam - root)/2
        y = L if kind == 0 else -(x + np.sqrt(max(x*x + 4*L*mu*mu, 0.0)))/(2*L)
    first = abs(m)
    if int(round(ell - first)) % 2 != (1 if kind == 0 else 0):
        first += 1                                         # the wave contains only every second j
    n = int(max(ell - first, 0)/2) + 10 + int(a*x)
    M, dM = np.zeros((n + 2, n)), np.zeros((n + 2, n))
    A, right = np.zeros((n + 1, n + 1)), np.zeros(n + 1)
    v, change = np.ones(n), 1.0
    _angular(kind, y, x, mu, a, m, first, n, M, dM)
    square = np.dot(M.T, M)
    shift = 1e-14*np.trace(square)
    for i in range(n):
        square[i, i] += shift
    for _ in range(4):
        try:
            v = np.linalg.solve(square, v)
        except Exception:                                  # singular: no result for this wave
            return np.nan, 1.0, 1.0
        v /= np.sqrt(np.sum(v*v))
    for _ in range(12):                                    # Newton's method for M(y) v = 0
        b, rest = y*np.dot(dM, v), np.dot(M, v)       # the unknown is the relative change of y
        A[:n, :n] = np.dot(M.T, M)
        for i in range(n):
            for j in range(n):
                A[i, j] += v[i]*v[j]
        A[:n, n] = np.dot(M.T, b)
        A[n, :n] = A[:n, n]
        A[n, n] = np.sum(b*b)
        right[:n], right[n] = -np.dot(M.T, rest), -np.sum(b*rest)
        try:
            step = np.linalg.solve(A, right)
        except Exception:
            return np.nan, 1.0, 1.0
        v = v + step[:n]
        v /= np.sqrt(np.sum(v*v))
        y, change = y*(1 + step[n]), abs(step[n])
        if change < 3e-14:
            break
        _angular(kind, y, x, mu, a, m, first, n, M, dM)
    return y, change, abs(v[n - 1])


# --- The radial equation --------------------------------------------------------
@njit(cache=True)
def _ingoing_kerr(rho, x, mu, a, m, lam, alpha, beta, extra):
    """v = R'/R of the wave going in by (5910), and whether it is good enough."""
    N = 26
    k2, D0, D1 = (x - mu)*(x + mu), rho*rho - rho + a*a, 2*rho - 1
    q0, q1 = alpha + beta*rho*rho, 2*beta*rho
    g, w, b, base = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)     # g = 1/Delta, w = 1/q
    for n in range(N):
        g[n] = ((1.0 if n == 0 else 0.0) - (D1*g[n - 1] if n else 0.0) - (g[n - 2] if n > 1 else 0.0))/D0
        w[n] = ((1.0 if n == 0 else 0.0) - (q1*w[n - 1] if n else 0.0) - (beta*w[n - 2] if n > 1 else 0.0))/q0
    t0 = x*rho - a*m                                       # K = x Delta + t0 + x t
    top0, top1 = 2*x*t0 - lam - mu*mu*(rho - a*a), 2*x*x - mu*mu
    for n in range(N):
        b[n] = D1*g[n] + (2*g[n - 1] if n else 0.0) - 2*beta*(rho*w[n] + (w[n - 1] if n else 0.0))
        base[n] = (k2 if n == 0 else 0.0) + top0*g[n] + (top1*g[n - 1] if n else 0.0)
        for i in range(n + 1):                             # 1/Delta^2 and rho^2/(q Delta)
            other = g[n - i]
            left = t0*t0*g[i] + (2*x*t0*g[i - 1] if i else 0.0) + (x*x*g[i - 2] if i > 1 else 0.0)
            right = rho*rho*w[i] + (2*rho*w[i - 1] if i else 0.0) + (w[i - 2] if i > 1 else 0.0)
            base[n] += (left - 2*extra*right)*other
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
def _wave_kerr(x, mu, a, m, lam, alpha, beta, extra):
    """Gamma of (5917) and the number of steps."""
    k, d = np.sqrt((x - mu)*(x + mu)), np.sqrt((1 - 2*a)*(1 + 2*a))
    plus = (1 + d)/2
    K, less = plus*x - a*m, mu*mu/(x + k)
    if K == 0:
        return 0.0, 0
    # (5913) in rising powers of z = rho - rho_+, multiplied by q
    q = np.array([alpha + beta*plus*plus, 2*beta*plus, beta])
    D, r = np.array([0.0, d, 1.0]), np.array([plus, 1.0])
    P, Q = np.zeros(5, np.complex128), np.zeros(5, np.complex128)
    S, t = np.zeros(5, np.complex128), np.zeros(5, np.complex128)
    phase = np.array([-1j*K, -1j*x - 1j*k*d, -1j*k])
    _product(q, D, P)
    _product(q, np.array([d - 2j*K, 2 - 2j*x - 2j*k*d, -2j*k]), Q)
    _product(r, D, t)
    Q -= 2*beta*t
    _product(q, np.array([-lam - (mu*plus)**2 - 1j*x - 1j*k*d + 2*K*less, 2*x*less - mu*mu - 2j*k]), S)
    _product(r, phase, t)
    S -= 2*beta*t
    S[:3] -= 2*extra*np.array([plus*plus, 2*plus, 1.0])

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
    z = min(0.25*d/(1 + abs(K)/d/2), 0.4/x)
    value, slope = 0j, 0j
    for n in range(ORDER, 0, -1):
        value, slope = value*z + y[n], slope*z + n*y[n]
    value = value*z + y[0]
    logarithm, steps = 0.0, 0
    p1, q1, s1 = np.zeros(5, np.complex128), np.zeros(5, np.complex128), np.zeros(5, np.complex128)
    while steps < 20000:
        rho, Delta = plus + z, z*(z + d)
        if rho*rho*(k*k + 2*x*x/rho) > 60 + 2*abs(lam) + 4*abs(extra)*rho*rho/(alpha + beta*rho*rho):
            v, good = _ingoing_kerr(rho, x, mu, a, m, lam, alpha, beta, extra)
            if good:                                       # (5917)
                front = -1j*K/(d*z) + 1j*(K - x*d)/(d*(z + d)) - 1j*k
                part = abs(slope + (front - np.conj(v))*value)**2*Delta
                return 4*K/(alpha + beta*plus*plus)*abs(v.imag)*(alpha + beta*rho*rho)/part*np.exp(-2*logarithm), steps
        h = min(0.4*z, 3/x, 2.5*Delta/(abs((rho*rho + a*a)*x - a*m) + 1e-300))
        if z > 20:                                         # far away the true wave number is smaller than x
            h = max(h, min(0.3*z, 2.5/(np.sqrt(k*k + 2*x*x/rho + abs(lam)/(rho*rho)) + 1/z)))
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


@njit(cache=True)
def _numbers(kind, y, x, mu, a, m):
    """lam, alpha, beta, extra of (5913) from the number y of _separation."""
    if kind == 0:
        w = a*(m - a*x)/y                                  # 1/nu
        return (mu*w)**2 - x*w - y, w*w, 1.0, x*w + y
    if kind == 2:
        nu, _ = _small_nu(y, x, mu, a*(m - a*x))
        return y, 1.0, nu*nu, (x + a*(m - a*x)*nu*nu)*nu
    sigma = x + a*(m - a*x)*y*y
    return (mu/y)**2 - sigma/y, 1.0, y*y, sigma*y


@njit(cache=True, parallel=True)
def _all_waves(kind, x, mu, a, ell, m, out):
    for i in prange(len(x)):
        y, change, tail = _separation(kind[i], x[i], mu[i], a[i], ell[i], m[i])
        if np.isnan(y):
            out[i] = np.nan
            continue
        lam, alpha, beta, extra = _numbers(kind[i], y, x[i], mu[i], a[i], m[i])
        out[i, 0], out[i, 1] = _wave_kerr(x[i], mu[i], a[i], m[i], lam, alpha, beta, extra)
        out[i, 2], out[i, 3], out[i, 4] = y, change, tail


def transmission(kind, x, mu, spin_a, ell, m, details=False):
    """Gamma of (5917); any argument may be an array. Negative if the rotation amplifies the wave.

    nu can be wrong for the lowest ell at x > 1.1 and fast rotation, where |nu| a > 1. Gamma is almost 1 there and the hole hardly
    emits such waves. With details=True, a change or tail above 1e-10 shows most bad cases, but not all.
    With details=True: (Gamma, nu, last change of nu, last coefficient of the angular series).
    """
    kind, x, mu, spin_a, ell, m = np.broadcast_arrays(*(np.asarray(v, float) for v in (kind, x, mu, spin_a, ell, m)))
    if not (np.isin(kind, (0, 1, 2)).all() and (mu > 0).all() and (x > mu).all() and (ell >= np.maximum(abs(m), kind < 2)).all()
            and (spin_a >= 0).all() and (spin_a < 1).all()):
        raise ValueError("need kind 0, 1 or 2, x > mu > 0, 0 <= spin_a < 1, ell >= |m|, and ell >= 1 for kinds 0 and 1")
    shape = x.shape
    kind, x, mu, a, ell, m = (np.array(v).ravel() for v in (kind, x, mu, spin_a/2, ell, m))
    out = np.zeros((len(x), 5))
    _all_waves(kind, x, mu, a, ell, m, out)
    if details:
        with np.errstate(divide="ignore"):
            nu = np.where(kind == 0, out[:, 2]/(a*(m - a*x)), out[:, 2])
            nu = np.where(kind == 2, [_small_nu(*v)[0] for v in zip(out[:, 2], x, mu, a*(m - a*x))], nu)
        return tuple(v.reshape(shape)[()] for v in (out[:, 0], nu, out[:, 3], out[:, 4]))
    return out[:, 0].reshape(shape)[()]


# --- Sums over all waves, and the losses ----------------------------------------
def wave_sum(x, mu, spin_a, small=1e-10):
    """(Q, J) of (5918) for one of the three spin states of W or Z; x is an array, mu and spin_a are numbers."""
    x = np.atleast_1d(np.asarray(x, float))
    heat, turn = temperature(spin_a), rotation(spin_a)
    peak, reach = x*min(3, 1/max(turn, 1e-9)), 10 - np.log(small)
    Q, J, active, ell = np.zeros(len(x)), np.zeros(len(x)), np.arange(len(x)), 0
    doubt = np.zeros(len(x))                               # the largest possible share of waves without a result
    while len(active):
        X = x[active]
        m = np.arange(2*ell + 1.0) - ell
        y = (X - m[:, None]*turn)/heat
        row, column = np.nonzero(y < np.maximum(y.min(0), 0) + reach)      # the others are too weak to matter
        kinds = np.arange(int(ell == 0)*2, 3)
        gamma = transmission(kinds[:, None], X[column], mu, spin_a, ell, m[row])
        failed = np.isnan(gamma)
        if (failed & (y[row, column] < 10)).any():
            i, j = np.argwhere(failed & (y[row, column] < 10))[0]
            raise ArithmeticError(f"no result for {KINDS[kinds[i]]}, ell = {ell}, m = {m[row][j]:g}, x = {X[column][j]!r}, mu = {mu!r}, a_* = {spin_a!r}")
        gamma[failed] = 1.0                                # the weak spot: Gamma is almost 1 and the thermal factor tiny
        factor = 1/np.expm1(np.minimum(y[row, column], 700))/3
        part = gamma.sum(0)*factor
        np.add.at(doubt, active[column], failed.sum(0)*factor)
        term, twist = np.zeros(len(X)), np.zeros(len(X))
        np.add.at(term, column, part)
        np.add.at(twist, column, m[row]*part)
        Q[active] += term
        J[active] += twist
        active = active[~((abs(term) <= small*abs(Q[active])) & (ell > peak[active] + 2))]
        ell += 1
    if (doubt > 1e-3*abs(Q)).any():
        warnings.warn(f"waves without a result may matter: mu = {mu:.6g}, a_* = {spin_a:.6g}, up to {np.max(doubt/abs(Q)):.1e} of Q")
    return Q, J


def losses(mu, spin_a, nodes=10, small=1e-8, quick=False):
    """(f, g) of (5897) for one of the three spin states of W or Z. quick: for tables, good to about 1e-5."""
    if quick:
        nodes, small = 6, 1e-4
    t, w = np.polynomial.legendre.leggauss(nodes)
    t3, w3 = np.polynomial.legendre.leggauss(4*nodes)
    v, total, before = (t3 + 1)/2, np.zeros(2), np.full(2, np.nan)
    low, top, first = mu, max(mu + 1.0, 2.0, 4*rotation(spin_a)), True
    while True:
        limits = _panels(1, spin_a, low, top)
        half = np.diff(limits)/2
        x, weight = (limits[:-1, None] + half[:, None]*(t + 1)).ravel(), (half[:, None]*w).ravel()
        if first:                                          # more points near the threshold, (5845)
            x = np.concatenate([low + 2*half[0]*v**3, x[nodes:]])
            weight = np.concatenate([half[0]*w3*3*v**2, weight[nodes:]])
        x = np.maximum(x, mu*(1 + 1e-7))
        Q, J = wave_sum(x, mu, spin_a, small/100)
        more = np.array([np.sum(weight*x*Q), np.sum(weight*J)])
        total += more
        if not first and abs(more[0]) <= small*abs(total[0]):
            if quick and (abs(more) < 0.5*abs(before)).all():
                total += more/(before/more - 1)            # the pieces fall like a geometric series
            if not quick or np.isfinite(before).all():
                return total[0]/(8*np.pi), total[1]/(4*np.pi*spin_a) if spin_a else np.nan
        if not first:
            before = more
        low, top, first = top, top + 1.0, False
