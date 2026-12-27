"""Precise transmission for particles with mass and electric charge: kerr_precise.py with K of (6013). q as in charge.py."""
from math import exp

from flint import acb, arb, ctx

from .kerr_precise import _dirac_separation, _middle, _separation, _times


def scalar(x, mu, spin_a, ell, m, q, digits=25):
    """Gamma for spin 0 with charge."""
    s = 0
    old = ctx.dps
    try:
        ctx.dps = digits + 25
        x, a, mu, q0 = arb(x), arb(spin_a)/2, arb(mu), arb(q)
        wave_number = (x*x - mu*mu).sqrt()
        d = (1 - 4*a*a).sqrt()
        plus, i, terms = (1 + d)/2, acb(0, 1), int(2.6*digits) + 30
        K = plus*(x - q0) - a*m
        lam = _separation(s, a*wave_number, ell, m) + (a*x)**2 - 2*m*a*x

        def equation(r):
            """P, Q, S as polynomials in t = rho - r."""
            D, D1, k = [r*r - r + a*a, 2*r - 1, arb(1)], [2*r - 1, arb(2)], [(r*r + a*a)*x - a*m - q0*r, 2*r*x - q0, x]
            S = _times(k, k)
            for n, v in enumerate(_times(D1, k)):
                S[n] -= i*s*v
            for n, v in enumerate(_times(D, [4*i*s*x*r - lam, 4*i*s*x])):
                S[n] += v
            for n, v in enumerate(_times(D, [(mu*r)**2, 2*mu*mu*r, mu*mu])):
                S[n] -= v
            return _times(D, D), [(s + 1)*v for v in _times(D, D1)] + [acb(0)], S

        # At the horizon: R = z^p (1 + ...), the wave going in
        P, Q, S = equation(plus)
        P[0] = P[1] = Q[0] = acb(0)
        S[0], p, c = K*K - i*s*d*K, -s - i*K/d, [acb(1)]
        for n in range(1, terms):
            total = acb(0)
            for j in range(1, min(n, 4) + 1):
                e = p + n - j
                total += c[n - j]*((P[j + 2]*e*(e - 1) if j < 3 else 0) + (Q[j + 1]*e if j < 4 else 0) + S[j])
            e = p + n
            c.append(-total/(P[2]*e*(e - 1) + Q[1]*e + S[0]))
        wild = abs(float(K/d))
        z = (d/10/(1 + wild/10)).mid()
        R, slope = acb(0), acb(0)
        for n in reversed(range(terms)):
            R, slope = R*z + c[n], slope*z + (p + n)*c[n]
        front = (p*acb(z).log()).exp()
        R, slope = _middle(R*front), _middle(slope*front/z)

        # Outwards in Taylor steps
        end = max(2.3*digits/float(wave_number), 3*ell*ell/float(wave_number), 1)
        while float(z) < end:
            r = plus + z
            wave = float(abs((r*r + a*a)*x - a*m)/(z*(z + d)))
            h = arb(min(float(z)/4, 2/(wave + 1e-300), 2/float(x)))
            P, Q, S = equation(r)
            c = [R, slope]
            for n in range(terms):
                total = acb(0)
                for j in range(min(n, 4) + 1):
                    k = n - j
                    if j:
                        total += P[j]*((k + 2)*(k + 1))*c[k + 2]
                    total += Q[j]*(k + 1)*c[k + 1] + S[j]*c[k]
                c.append(-total/(P[0]*((n + 2)*(n + 1))))
            R, slope = acb(0), acb(0)
            for n in reversed(range(len(c))):
                slope = slope*h + R
                R = R*h + c[n]
            R, slope, z = _middle(R), _middle(slope), (z + h).mid()

        # Far away: the two waves e^(-+ i x rho) rho^p (1 + ...)
        r, waves = plus + z, []
        P, Q, S = equation(arb(0))
        for sign in (-1, 1):
            g = sign*i*wave_number
            B = [Q[n] + 2*g*P[n] for n in range(5)]
            C = [S[n] + g*Q[n] + g*g*P[n] for n in range(5)]
            p, c = -C[3]/B[4], [acb(1)]
            for n in range(1, int(2*digits)):
                total = acb(0)
                for q in range(max(0, n - 5), n):
                    e, k = p - q, 3 - n + q
                    if k >= 0:
                        total += c[q]*C[k]
                    if k >= -1:
                        total += c[q]*e*B[k + 1]
                    if k >= -2:
                        total += c[q]*e*(e - 1)*P[k + 2]
                c.append(-total/((p - n)*B[4] + C[3]))
            value = sum((v*r**(-n) for n, v in enumerate(c)), acb(0))
            change = sum((v*(p - n)*r**(-n - 1) for n, v in enumerate(c)), acb(0))
            front = (p*acb(r).log() + g*r).exp()
            waves.append((value*front, (change + g*value)*front))
        (u, du), (v, dv) = waves
        size = d**int(2*s)*abs((u*dv - du*v)/(R*dv - slope*v))**2
        return (K/wave_number*size).mid()
    finally:
        ctx.dps = old


def spinor(x, mu, spin_a, j, m, sign, q, digits=20):
    """Gamma for spin 1/2 with charge, from the single equation (5894) for the ratio q = G/F."""
    old = ctx.dps
    try:
        ctx.dps = digits + 25
        x, a, mu, q0, i = arb(x), arb(spin_a)/2, arb(mu), arb(q), acb(0, 1)
        k, d, terms = (x*x - mu*mu).sqrt(), (1 - 4*a*a).sqrt(), 2*digits + 40
        plus = (1 + d)/2
        lam = _dirac_separation(a*x, a*mu, j, m, sign)

        def series(z, q):
            """Taylor series of q at rho_+ + z; at the horizon (z = 0) q follows from the equation."""
            r, c, square = plus + z, [], []
            D, D1 = z*(z + d), 2*z + d
            K = [(r*r + a*a)*x - a*m - q0*r, 2*r*x - q0, x]
            E = _times([D, D1, arb(1)], [lam - i*mu*r, -i*mu])
            for n in range(terms):
                total = acb(0)                             # right side of (5894) at order n - 1 or n
                if z == 0:
                    for p in range(1, min(n, 2) + 1):
                        total += 2*i*K[p]*c[n - p]
                    for p in range(1, min(n, 3) + 1):
                        total -= E[p]*square[n - p]
                    total += (lam + i*mu*r if n == 0 else i*mu if n == 1 else 0) - (n*c[n - 1] if n else 0)
                    c.append(total/(d*(n + arb(0.5)) - 2*i*K[0]))
                elif n == 0:
                    c.append(q)
                else:
                    e = n - 1
                    for p in range(min(e, 2) + 1):
                        total += 2*i*K[p]*c[e - p]
                    for p in range(min(e, 3) + 1):
                        total -= E[p]*square[e - p]
                    total += (lam + i*mu*r if e == 0 else i*mu if e == 1 else 0) - D1*(e + arb(0.5))*c[e]
                    if e:
                        total -= e*c[e - 1]
                    c.append(total/(n*D))
                c[-1] = _middle(c[-1])
                square.append(sum((c[p]*c[n - p] for p in range(n + 1)), acb(0)))
            return c

        def advance(c, most):
            """Move by a fifth of the radius of convergence, estimated from the last terms."""
            size = max(float(abs(c[n]).log()/n) if abs(c[n]) > 0 else -1e9 for n in range(terms - 6, terms))
            h = min(most, 0.2*exp(-size))
            value = acb(0)
            for v in reversed(c):
                value = value*h + v
            return _middle(value), h

        q, h = advance(series(arb(0), None), float(d)/5)
        z, end = arb(h), max(2.3*digits/float(k), 3*(j + 1)**2/float(k), 2)*(1 + float(mu/k)**2/4)
        while float(z) < end:
            q, h = advance(series(z, q), float(z)/3)
            z = (z + h).mid()

        # The wave going in, from its series in 1/rho
        r, c, s, K0 = plus + z, [-mu/(x + k)], [], a*(a*x - m)
        s.append(c[0]*c[0])
        value, last = acb(c[0]), None
        for n in range(1, 6*digits):
            c1, c2, c3 = (c[n - p] if n >= p else acb(0) for p in (1, 2, 3))
            s1, s2, s3 = (s[n - p] if n >= p else acb(0) for p in (1, 2, 3))
            square = sum((c[p]*c[n - p] for p in range(1, n)), acb(0))
            total = -n*c1 + (n - 1)*c2 - a*a*(n - 2)*c3 - 2*i*K0*c2 + 2*i*q0*c1 + c1 - c2/2 - (lam if n == 1 else 0)
            total += -i*mu*square + (lam + i*mu)*s1 - (lam + i*mu*a*a)*s2 + lam*a*a*s3
            c.append(_middle(total/(2*i*k)))
            s.append(square + 2*c[0]*c[n])
            term = c[n]*r**(-n)
            if last is not None and abs(float(abs(term))) > last > 0 and n > 6:
                break
            value, last = value + term, float(abs(term))
            if last < 10.0**(-digits - 8):
                break
        if last > 10.0**(-digits + 4):
            raise ArithmeticError("the series far away is not good enough")
        D, far = z*(z + d), value/r
        return ((1 - D*abs(q)**2)*(1 - D*abs(far)**2)/abs(1 - D*q*far.conjugate())**2).mid()
    finally:
        ctx.dps = old
