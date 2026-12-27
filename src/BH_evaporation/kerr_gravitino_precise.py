"""Precise transmission for spin 3/2 with mass around rotating holes.

Same equation as kerr_gravitino.py and the same u and nu, but many digits, and Gamma from the amplitude far away, (5988).
"""
from flint import acb, arb, ctx
from numpy import roots

from .kerr_precise import _middle, _times


def _add(*polynomials):
    out = [acb(0)]*max(len(p) for p in polynomials)
    for p in polynomials:
        for n, v in enumerate(p):
            out[n] += v
    return out


def _slope(p):
    return [n*v for n, v in enumerate(p)][1:]


def transmission(x, mu, spin_a, m, u, nu, digits=20):
    """Gamma of one wave with the pair (u, nu) from kerr_gravitino.separations."""
    old = ctx.dps
    try:
        ctx.dps = digits + 30
        x, mu, a, u, nu, i, terms = arb(x), arb(mu), arb(spin_a)/2, arb(u), arb(nu), acb(0, 1), int(2.6*digits) + 40
        k, e, L = (x*x - mu*mu).sqrt(), u - x, arb(1)/4 - nu + a*x*(a*x - 2*m)
        d, q = (1 - 4*a*a).sqrt(), 1 - L
        plus = (1 + d)/2
        K = x*plus - a*m
        cubic = [mu + 4*i*mu*(a*m - a*a*x) + i*(mu*mu*(x*q - 4*x - 7*u*q + 4*u) - 4*e*(u + x)**2)/(3*mu**3),
                 acb((3*mu*mu*(L - 1)/2 - 2*e*(2*x + e))/mu), 2*i*mu*e, acb(mu**3)]
        half = arb(1)/2

        def equation(r):
            """P, Q, S in powers of t = rho - r."""
            line = [r, arb(1)]
            A = _add([cubic[0]], [cubic[1]*v for v in line], [cubic[2]*v for v in _times(line, line)],
                     [cubic[3]*v for v in _times(line, _times(line, line))])
            D, D1 = [r*r - r + a*a, 2*r - 1, arb(1)], [2*r - 1, arb(2)]
            B = [5*(r - half) - 2*i*x*r + 2*i*a*m, 5 - 2*i*x]
            V = _add([k*k*v for v in _times(line, line)], [(x*x - 3*i*x)*v for v in line], [4 - L + a*x*(a*x - 2*m) - 5*i*x/2])
            A1 = _slope(A)
            C = _add(D1, [-v for v in B], [i*x*v for v in D])
            return (_times(A, D), _add(_times(A, B), [-v for v in _times(D, A1)]) + [acb(0)],
                    _add(_times(A, V), _times(D, _slope(A1)), _times(C, A1)))

        # At the horizon: a power series that begins with 1, the wave going in
        P, Q, S = equation(plus)
        P[0] = acb(0)
        c = [acb(1)]
        for n in range(1, terms):
            total = acb(0)
            for q in range(1, min(n, 6) + 1):
                e0 = n - q
                total += c[e0]*((P[q + 1]*e0*(e0 - 1) if q + 1 < len(P) else 0) + (Q[q]*e0 if q < len(Q) else 0)
                                + (S[q - 1] if q - 1 < len(S) else 0))
            c.append(-total/(n*(P[1]*(n - 1) + Q[0])))

        # The zeros of A limit the steps
        zeros = roots([complex(v) for v in reversed(cubic)])
        near = min(abs(v - float(plus)) for v in zeros)
        z = arb(min(float(d)/10/(1 + abs(float(K/d))/3), 0.1/(1 + float(x)/5), near/10))
        y, slope = acb(0), acb(0)
        for n in reversed(range(terms)):
            slope = slope*z + y
            y = y*z + c[n]
        y, slope = _middle(y), _middle(slope)

        # Outwards in Taylor steps
        end = max(2.5*digits/float(k), 3*abs(float(L))/float(k), 4*max(abs(v) for v in zeros), 1)*(1 + float(mu/k)**2/2)
        while float(z) < end:
            r, now = plus + z, float(z)
            near = min(abs(v - float(r)) for v in zeros)
            wave = abs(float((r*r + a*a)*x - a*m))/(now*(now + float(d)))
            h = arb(min(now/4, 2/(wave + 1e-300), 2/float(x), near/4))
            P, Q, S = equation(r)
            c = [y, slope]
            for n in range(terms):
                total = acb(0)
                for q in range(min(n, 5) + 1):
                    e0 = n - q
                    if q:
                        total += P[q]*((e0 + 2)*(e0 + 1))*c[e0 + 2]
                    total += Q[q]*(e0 + 1)*c[e0 + 1] + S[q]*c[e0]
                c.append(-total/(P[0]*((n + 2)*(n + 1))))
            y, slope = acb(0), acb(0)
            for v in reversed(c):
                slope = slope*h + y
                y = y*h + v
            y, slope, z = _middle(y), _middle(slope), (z + h).mid()

        # Far away: the two waves e^(-+ i k rho) rho^p (1 + ...)
        r, waves = plus + z, []
        P, Q, S = equation(arb(0))
        for direction in (-1, 1):
            g = direction*i*k
            B = [Q[n] + 2*g*P[n] for n in range(6)]
            C = [S[n] + g*Q[n] + g*g*P[n] for n in range(6)]
            p, c, value, size = -C[4]/B[5], [acb(1)], acb(1), 1.0
            change = p/r
            for n in range(1, 8*digits):
                total = acb(0)
                for m in range(max(0, n - 6), n):
                    e0, q = p - m, 4 - n + m
                    total += c[m]*((C[q] if q >= 0 else 0) + (e0*B[q + 1] if q >= -1 else 0) + (e0*(e0 - 1)*P[q + 2] if q >= -2 else 0))
                c.append(_middle(total/(n*B[5])))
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
        C2 = abs((y*dv - slope*v)/(u*dv - du*v))**2        # |amplitude|^2 of the wave going in
        w = 4*x*x - mu*mu
        X = ((x + k)/mu)**3
        H = (4*K*K + d*d/4)*(4*K*K + 9*d*d/4)/abs(cubic[0] + plus*(cubic[1] + plus*(cubic[2] + plus*cubic[3])))**2
        return (H*w/((X*X - 1)*C2)).mid()                  # (5988)
    finally:
        ctx.dps = old
