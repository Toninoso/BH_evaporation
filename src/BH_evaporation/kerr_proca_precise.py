"""Precise transmission for spin 1 with mass around rotating holes, by another route than kerr_proca.py.

The number nu comes from kerr_proca.py (16 digits). The radial equation (5913) is solved for R itself, multiplied by q Delta.
"""
from flint import acb, arb, ctx

from . import kerr_proca
from .kerr_precise import _middle, _times
from .proca_precise import _add


def transmission(kind, x, mu, spin_a, ell, m, digits=20):
    """Gamma of one wave, kind 0 (odd), 1 (even) or 2 (longitudinal)."""
    y = kerr_proca._separation(float(kind), x, mu, spin_a/2, float(ell), float(m))[0]
    numbers = kerr_proca._numbers(float(kind), y, x, mu, spin_a/2, float(m))
    old = ctx.dps
    try:
        ctx.dps = digits + 25
        x, mu, a, i, terms = arb(x), arb(mu), arb(spin_a)/2, acb(0, 1), int(2.6*digits) + 40
        L, alpha, beta, extra = (arb(v) for v in numbers)
        k, d = (x*x - mu*mu).sqrt(), (1 - 4*a*a).sqrt()
        plus = (1 + d)/2
        K = plus*x - a*m

        def equation(r):
            """P, Q, S in powers of t = rho - r."""
            line, D, D1 = [r, arb(1)], [r*r - r + a*a, 2*r - 1, arb(1)], [2*r - 1, arb(2)]
            square = _times(line, line)
            q, DD = _add([alpha], [beta*v for v in square]), _times(D, D)
            Q = _add(_times(q, _times(D, D1)), [-2*beta*v for v in _times(line, DD)])
            turning = [(r*r + a*a)*x - a*m, 2*r*x, x]
            inner = _add(_times(turning, turning), [-v for v in _times(D, _add([L], [mu*mu*v for v in square]))])
            return _times(q, DD), Q, _add(_times(q, inner), [-2*extra*v for v in _times(square, D)])

        # At the horizon: R = z^p (1 + ...), the wave going in
        P, Q, S = equation(plus)
        P[0] = P[1] = Q[0] = acb(0)
        S[0], p, c = K*K*(alpha + beta*plus*plus), -i*K/d, [acb(1)]
        for n in range(1, terms):
            total = acb(0)
            for j in range(1, min(n, 6) + 1):
                e = p + n - j
                total += c[n - j]*((P[j + 2]*e*(e - 1) if j + 2 < len(P) else 0) + (Q[j + 1]*e if j + 1 < len(Q) else 0)
                                   + (S[j] if j < len(S) else 0))
            e = p + n
            c.append(-total/(P[2]*e*(e - 1) + Q[1]*e + S[0]))
        z = (d/10/(1 + abs(float(K/d))/10)).mid()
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
            r = plus + z
            wave = float(abs((r*r + a*a)*x - a*m)/(z*(z + d)))
            h = arb(min(float(z)/4, 2/(wave + 1e-300), 2/float(x)))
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
        r, waves = plus + z, []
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
        return (K/(alpha + beta*plus*plus)*beta/(k*C2)).mid()     # as (5906)
    finally:
        ctx.dps = old
