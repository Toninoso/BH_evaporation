"""Precise transmission for spin 1 with mass around holes at rest, by another route than proca.py.

It solves (5905) for R itself, multiplied by q Delta:  P R'' + Q R' + S R = 0, with polynomials P, Q, S in rho.
"""
from flint import acb, arb, ctx

from .kerr_precise import _middle, _times


def _add(*polynomials):
    out = [acb(0)]*max(len(p) for p in polynomials)
    for p in polynomials:
        for n, v in enumerate(p):
            out[n] += v
    return out


def transmission(kind, x, mu, ell, digits=20):
    """Gamma of one wave, kind 0 (odd), 1 (even) or 2 (longitudinal). x and mu may be text such as "0.3"."""
    old = ctx.dps
    try:
        ctx.dps = digits + 25
        x, mu, L, i, terms = arb(x), arb(mu), arb(ell*(ell + 1)), acb(0, 1), int(2.6*digits) + 40
        k, root = (x*x - mu*mu).sqrt(), (x*x + 4*L*mu*mu).sqrt()
        nu = -(x + root)/(2*L) if kind == 1 else 2*mu*mu/(x + root)
        alpha, beta, extra = (arb(0), arb(1), arb(0)) if kind == 0 else (arb(1), nu*nu, nu*x)

        def equation(r):
            """P, Q, S in powers of t = rho - r."""
            line, D, D1 = [r, arb(1)], [r*r - r, 2*r - 1, arb(1)], [2*r - 1, arb(2)]
            square = _times(line, line)
            q, DD = _add([alpha], [beta*v for v in square]), _times(D, D)
            Q = _add(_times(q, _times(D, D1)), [-2*beta*v for v in _times(line, DD)])
            inner = _add([x*x*v for v in _times(square, square)], [-v for v in _times(D, _add([L], [mu*mu*v for v in square]))])
            return _times(q, DD), Q, _add(_times(q, inner), [-2*extra*v for v in _times(square, D)])

        # At the horizon: R = z^p (1 + ...), the wave going in
        P, Q, S = equation(arb(1))
        p, c = -i*x, [acb(1)]
        for n in range(1, terms):
            total = acb(0)
            for j in range(1, min(n, 6) + 1):
                e = p + n - j
                total += c[n - j]*((P[j + 2]*e*(e - 1) if j + 2 < len(P) else 0) + (Q[j + 1]*e if j + 1 < len(Q) else 0)
                                   + (S[j] if j < len(S) else 0))
            e = p + n
            c.append(-total/(P[2]*e*(e - 1) + Q[1]*e + S[0]))
        z = arb(0.1/(1 + float(x)/5))
        R, slope = acb(0), acb(0)
        for n in reversed(range(terms)):
            R, slope = R*z + c[n], slope*z + (p + n)*c[n]
        front = (p*acb(z).log()).exp()
        R, slope = _middle(R*front), _middle(slope*front/z)

        # Outwards in Taylor steps
        end = max(2.3*digits/float(k), 3*ell*ell/float(k), 1)*(1 + float(mu/k)**2/2)
        if beta > 0:
            end += 2.5/float(beta)**0.5
        while float(z) < end:
            r, now = 1 + z, float(z)
            h = arb(min(now/4, 2*now/(float(x)*(1 + now)), 2/float(x)))
            P, Q, S = equation(r)
            c = [R, slope]
            for n in range(terms):
                total = acb(0)
                for j in range(min(n, 6) + 1):
                    e = n - j
                    if 0 < j < len(P):
                        total += P[j]*((e + 2)*(e + 1))*c[e + 2]
                    if j < len(Q):
                        total += Q[j]*(e + 1)*c[e + 1]
                    if j < len(S):
                        total += S[j]*c[e]
                c.append(-total/(P[0]*((n + 2)*(n + 1))))
            R, slope = acb(0), acb(0)
            for n in reversed(range(len(c))):
                slope = slope*h + R
                R = R*h + c[n]
            R, slope, z = _middle(R), _middle(slope), (z + h).mid()

        # Far away: the two waves e^(-+ i k rho) rho^p (1 + ...)
        r, waves = 1 + z, []
        P, Q, S = (v + [acb(0)]*(7 - len(v)) for v in equation(arb(0)))
        for sign in (-1, 1):
            g = sign*i*k
            B = [Q[n] + 2*g*P[n] for n in range(7)]
            C = [S[n] + g*Q[n] + g*g*P[n] for n in range(7)]
            p, c, value, change = -C[5]/B[6], [acb(1)], acb(1), None
            change, size = p/r, 1.0
            for n in range(1, 8*digits):
                total = acb(0)
                for m in range(max(0, n - 7), n):
                    e, j = p - m, 5 - n + m                # C_j, B_(j+1) and P_(j+2) meet at this order
                    total += c[m]*((C[j] if j >= 0 else 0) + (e*B[j + 1] if j >= -1 else 0) + (e*(e - 1)*P[j + 2] if j >= -2 else 0))
                c.append(_middle(-total/((p - n)*B[6] + C[5])))
                term = c[n]*r**(-n)
                now = float(abs(term))
                if now > size and n > 8:
                    break
                value, change, size = value + term, change + term*(p - n)/r, now
                if size < 10.0**(-digits - 8):
                    break
            if size > 10.0**(-digits + 4):
                raise ArithmeticError("the series far away is not good enough")
            front = (p*acb(r).log() + g*r).exp()
            waves.append((value*front, (change + g*value)*front))
        (u, du), (v, dv) = waves
        C2 = abs((R*dv - slope*v)/(u*dv - du*v))**2        # |amplitude|^2 of the wave going in
        return (x/(alpha + beta)*beta/(k*C2)).mid()        # (5906)
    finally:
        ctx.dps = old
