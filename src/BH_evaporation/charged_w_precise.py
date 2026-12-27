"""Precise transmission for the W with mass and charge around holes at rest, by another route than charged_w.py.

It follows the four equations (6021) for (a, b, c, E) all the way, and far away it uses the series in 1/rho of the waves going in.
"""
from flint import acb, acb_mat, arb, ctx

from .kerr_precise import _middle


def _matrices(x, mu, L, q):
    """rho^2 (rho - 1) y' = M(rho) y for y = (a, b, c, E): the entries as {(row, column): {power of rho: coefficient}}."""
    i = acb(0, 1)
    M = {(0, 1): {3: -i*x, 2: i*q}, (0, 3): {3: -1, 2: 1},
         (1, 0): {3: -i*x, 2: i*q}, (1, 1): {2: -2, 1: 2}, (1, 2): {1: L, 0: -L},
         (3, 0): {3: -mu*mu, 1: -L}, (3, 1): {1: i*q}, (3, 2): {1: -i*L*x, 0: i*L*q}, (3, 3): {2: -2, 1: 2}}
    if L > 0:
        M |= {(2, 0): {3: -i*q/L}, (2, 1): {5: mu*mu/L, 3: acb(1)}, (2, 3): {5: -i*x/L, 4: i*q/L}}
    return M


def _shifted(M, rho):
    """The same entries in powers of rho - rho_0, as lists of six coefficients."""
    out = {}
    for place, terms in M.items():
        p = [acb(terms.get(n, 0)) for n in range(6)]
        for i in range(5):
            for j in range(4, i - 1, -1):
                p[j] += rho*p[j + 1]
        out[place] = p
    return out


def _even(x, mu, L, q, end, terms):
    """The waves going into the hole at rho = 1 + z, z > end: z and the columns (a, b, c, E)."""
    M, i, p = _matrices(x, mu, L, q), acb(0, 1), -acb(0, 1)*(x - q)
    near, columns = _shifted(M, arb(1)), []
    first = [[acb(1), acb(1), acb(0), -(mu*mu + L - i*q)/p]]
    if L > 0:
        first.insert(0, [acb(0), acb(0), acb(1), acb(L)])
    inverse = [None]
    for n in range(1, terms):
        A = acb_mat([[(p + n if r == c else 0) - (near[r, c][0] if (r, c) in near else 0) for c in range(4)] for r in range(4)])
        inverse.append(A.inv())
    z = arb(0.1/(1 + float(abs(x))/5))
    for start in first:
        y = [start]
        for n in range(1, terms):
            right = [-2*(p + n - 1)*y[n - 1][r] - ((p + n - 2)*y[n - 2][r] if n > 1 else 0) for r in range(4)]
            for (r, c), m in near.items():
                for j in range(1, min(n, 5) + 1):
                    right[r] += m[j]*y[n - j][c]
            y.append([_middle(sum((inverse[n][r, c]*right[c] for c in range(4)), acb(0))) for r in range(4)])
        columns.append([_middle(sum((v[r]*z**n for n, v in enumerate(y)), acb(0))) for r in range(4)])
    while float(z) < end:
        rho, now = 1 + z, float(z)
        h = arb(min(now/4, 2*now/(float(x)*(1 + now)), 2/float(x)))
        here, D = _shifted(M, rho), [rho*rho*z, rho*(3*rho - 2), 3*rho - 1]    # rho^2 (rho - 1) in powers of t
        for k, column in enumerate(columns):
            y = [column]
            for n in range(terms):
                right = [-D[1]*n*y[n][r] - (D[2]*(n - 1)*y[n - 1][r] if n else 0) - ((n - 2)*y[n - 2][r] if n > 1 else 0) for r in range(4)]
                for (r, c), m in here.items():
                    for j in range(min(n, 5) + 1):
                        right[r] += m[j]*y[n - j][c]
                y.append([v/((n + 1)*D[0]) for v in right])
            total = [acb(0)]*4
            for v in reversed(y):
                total = [t*h + u for t, u in zip(total, v)]
            columns[k] = [_middle(t) for t in total]
        z = (z + h).mid()
    return z, columns


def _odd(x, mu, L, q, end, terms):
    """c and its slope for the odd wave going into the hole."""
    P, D = [arb(0), arb(0), arb(1), arb(-2), arb(1)], [arb(0), arb(-1), arb(1), arb(0), arb(0)]
    U = [arb(0), arb(L), q*q - L, mu*mu - 2*x*q, x*x - mu*mu]

    def around(p, rho):
        p = list(p)
        for i in range(4):
            for j in range(3, i - 1, -1):
                p[j] = p[j] + rho*p[j + 1]
        return p
    A, B, C = around(P, arb(1)), around(D, arb(1)), around(U, arb(1))
    p, y = -acb(0, 1)*(x - q), [acb(1)]
    for n in range(1, terms):
        total = acb(0)
        for j in range(1, min(n, 4) + 1):
            e = p + n - j
            total += y[n - j]*(C[j] + (A[j + 2]*e*(e - 1) if j < 3 else 0) + (B[j + 1]*e if j < 4 else 0))
        y.append(_middle(-total/((p + n)**2 - p*p)))
    z = arb(0.1/(1 + float(abs(x))/5))
    g, dg = (sum((k*v*z**n for n, (k, v) in enumerate(zip(ks, y))), acb(0)) for ks in ([1]*terms, [(p + n)/z for n in range(terms)]))
    while float(z) < end:
        now = float(z)
        h = arb(min(now/4, 2*now/(float(x)*(1 + now)), 2/float(x)))
        A, B, C = around(P, 1 + z), around(D, 1 + z), around(U, 1 + z)
        y = [_middle(g), _middle(dg)]
        for n in range(terms):
            total = acb(0)
            for j in range(min(n, 4) + 1):
                e = n - j
                total += C[j]*y[e] + B[j]*(e + 1)*y[e + 1] + (A[j]*(e + 2)*(e + 1)*y[e + 2] if j else 0)
            y.append(-total/(A[0]*(n + 2)*(n + 1)))
        g, dg = acb(0), acb(0)
        for v in reversed(y):
            dg, g = dg*h + g, g*h + v
        z = (z + h).mid()
    return z, _middle(g), _middle(dg)


def _going_in(rho, x, mu, L, q, digits, odd):
    """(alpha, beta, gamma) and slopes of the waves going in: e^(g rho) rho^p sum v_n rho^(-n), without the factor in front."""
    i, k = acb(0, 1), (x*x - mu*mu).sqrt()
    g, U = -i*k, [arb(0), arb(L), q*q - L, mu*mu - 2*x*q, x*x - mu*mu]
    p = (2*g*g - U[3])/(2*g)
    H, S, D = [0, -q, 2*q - x], [1, -2, 1], [0, -1, 1]
    waves = []
    for start in ([[acb(0), acb(0), acb(1)]] if odd else [[acb(1), x/k + acb(0), acb(0)]] + ([[acb(0), acb(0), acb(1)]] if L > 0 else [])):
        v, value, slope, size = [start], list(start), [(g + p/rho)*u for u in start], 1e300
        for n in range(1, 8*digits):
            total = [acb(0)]*3
            for s in (2, 3, 4):                            # what v_(n + 1 - s) gives at the order rho^(-n - 1)
                j = n + 1 - s
                if j < 0:
                    continue
                e, (a, b, c) = p - j, v[j]
                same = {2: e*(e - 1) - 4*g*e + g*g, 3: 2*g*e - 2*e*(e - 1), 4: e*(e - 1)}[s] + U[4 - s]
                own = {2: g, 3: e - g, 4: -e}[s]
                hh, ss, dd = (0, 0, 0) if odd else (i*H[4 - s], S[4 - s], D[4 - s])
                more = (same*a + hh*b, (same - 2*ss)*b + hh*a + 2*L*ss*c, (same + own)*c + 2*dd*b)
                total = [t + u for t, u in zip(total, more)]
            v.append([_middle(t/(2*g*n)) for t in total])
            term = [u*rho**(-n) for u in v[n]]
            now = max(float(abs(u)) for u in term)
            if now > size and n > 8:
                break
            value, slope, size = [t + u for t, u in zip(value, term)], [t + (g + (p - n)/rho)*u for t, u in zip(slope, term)], now
            if size < 10.0**(-digits - 8):
                break
        if size > 10.0**(-digits + 4):
            raise ArithmeticError("the series far away is not good enough: the energy is too close to the mass")
        waves.append((value, slope))
    return waves


def transmission(part, x, mu, ell, q, digits=20):
    """Gamma of (6026). part 0: the odd wave; 1: the sum of the even ones. x, mu and q may be text such as "0.3"."""
    old = ctx.dps
    try:
        ctx.dps = digits + 30
        x, mu, q, L, i, terms = arb(x), arb(mu), arb(q), ell*(ell + 1), acb(0, 1), int(2.6*digits) + 40
        k, kappa, odd = (x*x - mu*mu).sqrt(), x - q, part == 0
        end = max(2.3*digits/float(k), 3*ell*ell/float(k), 1)*(1 + float(mu/k)**2/2)
        if odd:
            z, c, dc = _odd(x, mu, L, q, end, terms)
        else:
            z, columns = _even(x, mu, L, q, end, terms)
        rho = 1 + z
        f, W = 1 - 1/rho, x - q/rho

        def four(value, slope):
            """(a, rho^2 E, c, L G) from (alpha, beta, gamma)."""
            a, b = value[0]/rho, value[1]/rho
            return [a, rho*rho*(-i*W*b/f - (slope[0] - a)/rho), value[2], L*(f*slope[2] - b)]

        def current(u, v):
            u = [t.conjugate() for t in u]
            return (u[0]*v[1] + u[2]*v[3] - u[1]*v[0] - u[3]*v[2])/(2*i)
        far = [four(*w) for w in _going_in(rho, x, mu, L, q, digits, odd)]
        if odd:
            near, horizon = [[acb(0), acb(0), c, L*f*dc]], acb_mat([[-L*kappa]])
        else:                                              # L G from the last line of (6021)
            near = [[a, rho*rho*E, c, mu*mu*rho*rho*b - i*W*rho*rho*E - i*q*a if L else acb(0)] for a, b, c, E in columns]
            horizon = -acb_mat([[L*kappa, -i*L], [i*L, (mu*mu + L)/kappa]]) if L else -acb_mat([[mu*mu/kappa]])
        n = len(far)
        mixed = acb_mat([[current(u, v) for v in near] for u in far]).inv()
        size = acb_mat([[current(u, v) for v in far] for u in far])
        cross = acb_mat([[mixed[c, r].conjugate() for c in range(n)] for r in range(n)])
        total = cross*horizon*mixed*size
        return sum((total[j, j].real for j in range(n)), arb(0)).mid()
    finally:
        ctx.dps = old
