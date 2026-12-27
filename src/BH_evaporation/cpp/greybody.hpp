// Greybody factors of a Schwarzschild black hole in double precision.
//
//   #include "greybody.hpp"
//   greybody::Result r = greybody::transmission(0.5, 0.3, 0.2, 0.5, +1);
//   if (!(r.error < 1e-8)) { /* do not trust r.Gamma */ }
//
// Units: r_s = 1, x = omega r_s/c, mu = m c r_s/hbar. Needs C++17 and no other library.
// Equation numbers refer to docs/equations.md. fast.py is the same method in Python.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace greybody {

using cplx = std::complex<double>;

struct Result {
    double Gamma, Reflection;   // transmission and reflection
    double error;               // estimated relative error of Gamma (not a strict bound)
    double radius;              // where the outward walk stopped
    int steps;
};

// The larger one. Unlike std::max, a nan always gives nan.
inline double larger(double a, double b) { return std::isnan(a) || a >= b ? a : b; }

namespace detail {

constexpr int ORDER = 32;       // order of the Taylor series
constexpr int JETS = 16;        // number of orders used in (5822)
constexpr double START = 7.0;   // first try to stop where k*rho exceeds this
constexpr double SMALL = 2e-16;

struct Mat { cplx a[2][2]; };
struct Equation { Mat A[5], H[2]; };              // A(u) = sum A[k] u^k, H(u) = H[0] + H[1] u
struct Series { cplx c[ORDER + 1][2]; };
using Jet = cplx[JETS];

// The only part that depends on the spin: (5803), (5804) and (5826).
inline Equation equation(double spin, double x, double mu, double ell, int sign) {
    if (!(spin == 0 || spin == 0.5 || spin == 1 || spin == 2))
        throw std::invalid_argument("spin must be 0, 0.5, 1 or 2");
    if (!(ell >= spin) || std::fmod(ell - spin, 1.0) != 0)
        throw std::invalid_argument("ell must be spin, spin + 1, spin + 2, ...");
    if (!(x > 0 && mu >= 0 && x >= mu && std::isfinite(x)))
        throw std::invalid_argument("need x > 0 and x >= mu >= 0");
    if (spin >= 1 && mu != 0)
        throw std::invalid_argument("spins 1 and 2 are available for massless fields only");
    const cplx i(0, 1);
    Equation e{};
    if (spin == 0.5) {
        if (sign != 1 && sign != -1) throw std::invalid_argument("sign must be 1 or -1");
        const double kappa = sign*(ell + 0.5);
        e.A[0] = {{{0, i*(x - mu)}, {i*(x + mu), 0}}};
        e.A[1] = {{{kappa + i*mu/2.0, i*mu/2.0}, {-i*mu/2.0, -kappa - i*mu/2.0}}};
        const double p = -(2*kappa + 1)/4, q = (2*kappa - 1)/4;
        e.A[2] = {{{p, p}, {q, q}}};
        e.H[0] = {{{0, 0.5}, {0.5, 0}}};
        e.H[1] = {{{-0.25, -0.25}, {-0.25, -0.25}}};
    } else {
        const double L = ell*(ell + 1), sigma = 1 - spin*spin;
        e.A[0] = {{{0, 1}, {(mu - x)*(mu + x), 0}}};
        e.A[1].a[1][0] = -mu*mu;
        e.A[2].a[1][0] = L;
        e.A[3].a[1][0] = sigma - L;
        e.A[4].a[1][0] = -sigma;
        e.H[0] = {{{0, -0.5*i}, {0.5*i, 0}}};
    }
    return e;
}

// Fill C[1], C[2], ... of (5816) at the horizon, or of (5818) elsewhere. C[0] is given.
inline void series(const Equation& e, double r0, cplx s, Series& S, bool horizon) {
    auto& C = S.c;
    double P[6] = {};
    const double cube[4] = {r0*r0*r0, 3*r0*r0, 3*r0, 1.0};
    for (int j = 0; j < 4; ++j) {
        P[j] += (r0 - 1)*cube[j];
        P[j + 1] += cube[j];
    }
    const double power[5] = {1, r0, r0*r0, r0*r0*r0, r0*r0*r0*r0};
    Mat B[5] = {};
    for (int k = 0; k < 5; ++k) {
        double binomial = 1;
        const int m = 4 - k;
        for (int j = 0; j <= m; ++j) {
            for (int p = 0; p < 2; ++p)
                for (int q = 0; q < 2; ++q) B[j].a[p][q] += e.A[k].a[p][q]*(binomial*power[m - j]);
            binomial *= double(m - j)/(j + 1);
        }
    }
    for (int n = 1; n <= ORDER; ++n) {
        cplx a = 0, b = 0;
        for (int j = 1; j <= std::min(n, horizon ? 4 : 5); ++j) {
            const int i = horizon ? j : j - 1, k = n - j;
            const cplx p = P[i + 1]*(horizon ? double(k) + s : cplx(k));
            a += (B[i].a[0][0] - p)*C[k][0] + B[i].a[0][1]*C[k][1];
            b += B[i].a[1][0]*C[k][0] + (B[i].a[1][1] - p)*C[k][1];
        }
        if (horizon) {
            const cplx d = double(n) + s, m00 = d - B[0].a[0][0], m11 = d - B[0].a[1][1];
            const cplx det = m00*m11 - B[0].a[0][1]*B[0].a[1][0];
            C[n][0] = (m11*a + B[0].a[0][1]*b)/det;
            C[n][1] = (m00*b + B[0].a[1][0]*a)/det;
        } else {
            C[n][0] = a/(P[0]*n);
            C[n][1] = b/(P[0]*n);
        }
    }
}

// Sum the series at distance h. Shorten h until the last terms are negligible.
inline double advance(const Series& S, double h, cplx y[2]) {
    const auto& C = S.c;
    const int N = ORDER;
    const double top = std::abs(C[N][0]) + std::abs(C[N][1]);
    const double next = std::abs(C[N - 1][0]) + std::abs(C[N - 1][1]);
    for (;;) {
        cplx a = 0, b = 0;
        for (int n = N; n >= 0; --n) {
            a = a*h + C[n][0];
            b = b*h + C[n][1];
        }
        const double hn = std::pow(h, N - 1), last = top*hn*h + next*hn;
        const double size = std::abs(a) + std::abs(b);
        if (!(last > SMALL*size) || h < 1e-12) {
            y[0] = a;
            y[1] = b;
            return h;
        }
        h *= std::clamp(std::pow(0.5*SMALL*size/last, 1.0/N), 0.5, 0.95);
    }
}

// g = Y2/Y1 of the outgoing wave at r, by iterating (5822). Returns the last correction.
inline double outgoing_ratio(const Equation& e, double r, cplx& best) {
    constexpr int M = JETS;
    Jet u, power = {1.0}, tmp, a[2][2] = {}, half, f, square = {}, g = {}, dg = {}, root = {};
    double sign = 1, rn = r;
    for (int n = 0; n < M; ++n, sign = -sign, rn *= r) u[n] = sign/rn;
    for (int k = 0; k < 5; ++k) {
        for (int p = 0; p < 2; ++p)
            for (int q = 0; q < 2; ++q)
                for (int n = 0; n < M; ++n) a[p][q][n] += e.A[k].a[p][q]*power[n];
        for (int n = 0; n < M; ++n) {
            tmp[n] = 0;
            for (int i = 0; i <= n; ++i) tmp[n] += power[i]*u[n - i];
        }
        std::copy(tmp, tmp + M, power);
    }
    for (int n = 0; n < M; ++n) {
        half[n] = (a[0][0][n] - a[1][1][n])/2.0;
        f[n] = -u[n];
    }
    f[0] += 1.0;
    for (int n = 0; n < M; ++n)
        for (int i = 0; i <= n; ++i) square[n] += half[i]*half[n - i];

    double smallest = 1e300;
    cplx previous = 0;
    best = 0;
    for (int turn = 0; turn < M; ++turn) {
        const int m = M - turn;
        for (int n = 0; n < m; ++n) {
            cplx t = square[n];
            for (int i = 0; i <= n; ++i) t += a[0][1][i]*(a[1][0][n - i] - dg[n - i]);
            if (n == 0) {
                const cplx z = std::sqrt(t);
                root[0] = z.imag() > 0 ? z : -z;
            } else {
                for (int i = 1; i < n; ++i) t -= root[i]*root[n - i];
                root[n] = t/(2.0*root[0]);
            }
        }
        for (int n = 0; n < m; ++n) {
            cplx t = a[1][0][n] - dg[n];
            for (int i = 1; i <= n; ++i) t -= (root[i] + half[i])*g[n - i];
            g[n] = t/(root[0] + half[0]);
        }
        if (turn) {
            const double change = std::abs(g[0] - previous);
            if (change < smallest) {
                best = g[0];
                smallest = change;
            } else if (change > 100*smallest) {
                break;
            }
            if (smallest < SMALL*std::abs(best)) break;
        }
        previous = g[0];
        for (int n = 0; n < m - 1; ++n) {
            cplx t = 0;
            for (int i = 0; i <= n; ++i) t += f[i]*double(n - i + 1)*g[n - i + 1];
            dg[n] = t;
        }
    }
    return smallest;
}

}  // namespace detail

// One partial wave. ell is l for spins 0, 1, 2 and j for spin 1/2; sign (+1 or -1) selects one of the
// two waves of spin 1/2. tol is the error estimate at which the outward walk stops.
inline Result transmission(double spin, double x, double mu, double ell, int sign = 1, double tol = 1e-10) {
    using namespace detail;
    const Equation e = equation(spin, x, mu, ell, sign);
    const auto& A = e.A;
    const auto& H = e.H;
    const cplx s(0, -x);

    // Ingoing wave at the horizon and its flux T.
    Series S;
    auto& C = S.c;
    cplx a00 = 0, a01 = 0;
    for (const Mat& m : A) {
        a00 += m.a[0][0];
        a01 += m.a[0][1];
    }
    C[0][0] = 1;
    C[0][1] = (s - a00)/a01;
    cplx flux = 0;
    for (int p = 0; p < 2; ++p)
        for (int q = 0; q < 2; ++q) flux += std::conj(C[0][p])*(H[0].a[p][q] + H[1].a[p][q])*C[0][q];
    const double T = std::abs(flux);

    cplx y[2];
    series(e, 1.0, s, S, true);
    double r = 1 + advance(S, 0.45, y), target = START;
    int steps = 1;
    for (; steps < 5000; ++steps) {
        const double u = 1/r;
        cplx m[2][2];
        for (int p = 0; p < 2; ++p)
            for (int q = 0; q < 2; ++q)
                m[p][q] = A[0].a[p][q] + u*(A[1].a[p][q] + u*(A[2].a[p][q] + u*(A[3].a[p][q] + u*A[4].a[p][q])));
        const cplx d = m[0][0] - m[1][1], square = -(0.25*d*d + m[0][1]*m[1][0]);
        const double k = std::sqrt(std::abs(square));
        if (square.real() > 0 && k*r > target && r > 2) {
            cplx g;
            const double dg = outgoing_ratio(e, r, g);
            const cplx h00 = H[0].a[0][0] + u*H[1].a[0][0], h01 = H[0].a[0][1] + u*H[1].a[0][1];
            const cplx h10 = H[0].a[1][0] + u*H[1].a[1][0], h11 = H[0].a[1][1] + u*H[1].a[1][1];
            const double norm = (h00 + h01*g + std::conj(g)*(h10 + h11*g)).real();
            const cplx c0 = h00 + std::conj(g)*h10, c1 = h01 + std::conj(g)*h11;
            const double part = std::abs(c0*y[0] + c1*y[1]), O = part*part/norm;
            const double wrong = dg*(std::abs(h10*y[0]) + std::abs(h11*y[1]))
                + 3*SMALL*std::sqrt(double(steps))*(std::abs(c0*y[0]) + std::abs(c1*y[1]));
            // The factor 10 is a safety margin, chosen by testing.
            const double error = 10*(2*part*wrong + wrong*wrong)/norm/(T + O) + 1e-14;
            if ((norm > 0 && error < tol) || target > 1e3)
                return {T/(T + O), O/(T + O), error, r, steps};
            target *= 1.3;
        }
        C[0][0] = y[0];
        C[0][1] = y[1];
        series(e, r, s, S, false);
        r += advance(S, std::min(0.45*(r - 1), 6*(r - 1)/(r*k + 1e-300)), y);
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {nan, nan, std::numeric_limits<double>::infinity(), r, steps};
}

}  // namespace greybody
