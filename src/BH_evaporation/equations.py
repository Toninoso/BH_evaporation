"""The common radial equation  dY/d(rho*) = A(u) Y,  u = r_s/r.

A(u) = A[0] + A[1] u + ... + A[4] u^4      (2 x 2 matrices)
H(u) = H[0] + H[1] u                       (conserved flux Y^dagger H Y)

Y = (psi, dpsi/d(rho*)) for spins 0, 1, 2 and (Z1, Z2) of (5825) for spin 0.5.

Units: r_s = 1, x = omega r_s / c, mu = m c r_s / hbar.
"""


def coefficients(spin, x, mu, ell, sign=1, i=1j):
    """Return (A, H) as nested lists.

    spin : 0, 0.5, 1 or 2
    ell  : orbital number l for spins 0, 1, 2; total j for spin 0.5
    sign : sign of kappa for spin 0.5 (ignored otherwise)
    i    : imaginary unit, so other number types can be used
    """
    if spin not in (0, 0.5, 1, 2):
        raise ValueError("spin must be 0, 0.5, 1 or 2")
    if ell < spin or (ell - spin) % 1 != 0:
        raise ValueError("ell must be spin, spin + 1, spin + 2, ...")
    if spin in (1, 2) and mu != 0:
        raise ValueError("spins 1 and 2 are available for massless fields only")

    if spin == 0.5:                                          # (5826)
        if sign not in (1, -1):
            raise ValueError("sign must be 1 or -1")
        kappa, one = sign * int(ell + 0.5), -i*i
        A = [[[0, i*(x - mu)], [i*(x + mu), 0]],
             [[kappa + i*mu/2, i*mu/2], [-i*mu/2, -kappa - i*mu/2]],
             [[-(2*kappa + 1)/one/4]*2, [(2*kappa - 1)/one/4]*2],
             [[0, 0], [0, 0]],
             [[0, 0], [0, 0]]]
        H = [[[0, one/2], [one/2, 0]], [[-one/4]*2]*2]
    else:                                                    # (5803), (5804)
        L, sigma = int(ell * (ell + 1)), int(1 - spin * spin)
        A = [[[0, 1], [(mu - x)*(mu + x), 0]],
             [[0, 0], [-mu*mu, 0]],
             [[0, 0], [L, 0]],
             [[0, 0], [sigma - L, 0]],
             [[0, 0], [-sigma, 0]]]
        H = [[[0, -i/2], [i/2, 0]], [[0, 0], [0, 0]]]
    return A, H


def channels(spin, ell):
    """Return [(sign, weight), ...]: the waves to add for one ell.

    For spin 0.5 both signs of kappa occur, each for one half of the
    2j + 1 weight per helicity state.
    """
    if spin == 0.5:
        n = int(2 * ell + 1)
        return [(1, n / 2), (-1, n / 2)]
    return [(1, int(2 * ell + 1))]
