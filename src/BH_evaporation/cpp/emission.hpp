// Hawking emission of a Schwarzschild black hole for one spin state, in kilograms, GeV and seconds.
#pragma once
#include "greybody.hpp"

#include <vector>

namespace greybody {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double G = 6.67430e-11;               // m^3 kg^-1 s^-2
constexpr double C = 299792458.0;               // m/s
constexpr double HBAR = 6.582119569e-25;        // GeV s
constexpr double HBAR_C = HBAR*C;               // GeV m

inline double radius(double M) { return 2*G*M/(C*C); }                    // metres
inline double temperature(double M) { return HBAR_C/(4*PI*radius(M)); }   // kT in GeV

// Sum of weight*Gamma over all waves. error is raised to the largest estimate of a wave that matters.
inline double wave_sum(double spin, double x, double mu, double& error) {
    double total = 0;
    for (double ell = spin;; ++ell) {
        double term = 0, estimate = 0;
        for (int sign = 1; sign >= (spin == 0.5 ? -1 : 1); sign -= 2) {
            const Result r = transmission(spin, x, mu, ell, sign);
            term += (spin == 0.5 ? ell + 0.5 : 2*ell + 1)*r.Gamma;
            estimate = std::max(estimate, r.error);
        }
        total += term;
        if (!(term <= 1e-12*total)) error = std::max(error, estimate);
        else if (ell > 3*x + spin + 1) return total;      // past the barrier the terms only fall
        if (std::isnan(total)) return total;
    }
}

// Points and weights of (5846) on [-1, 1].
struct Rule { std::vector<double> t, w; };
inline Rule gauss_legendre(int n) {
    Rule rule{std::vector<double>(n), std::vector<double>(n)};
    for (int i = 0; i < n; ++i) {
        double t = std::cos(PI*(i + 0.75)/(n + 0.5)), slope = 1;
        for (int turn = 0; turn < 100; ++turn) {
            double p = 1, q = 0;                          // P_k and P_(k-1)
            for (int k = 1; k <= n; ++k) {
                const double next = ((2*k - 1)*t*p - (k - 1)*q)/k;
                q = p;
                p = next;
            }
            slope = n*(t*p - q)/(t*t - 1);
            const double change = p/slope;
            t -= change;
            if (std::abs(change) < 1e-15) break;
        }
        rule.t[i] = t;
        rule.w[i] = 2/((1 - t*t)*slope*slope);
    }
    return rule;
}

struct Emission {
    double number, power;       // particles per second, GeV per second
    double error;               // largest error estimate among the waves used
};

// One spin state of a particle with rest energy m (GeV) from a hole of mass M (kg), (5844).
inline Emission emission(double spin, double M, double m, int points = 60) {
    const Rule rule = gauss_legendre(points);
    const double kT = temperature(M), scale = radius(M)/HBAR_C, edge[] = {0, 3, 12, 44};
    Emission sum{0, 0, 0};
    for (int part = 0; part < 3; ++part) {
        const double width = edge[part + 1] - edge[part];
        for (int i = 0; i < points; ++i) {
            const double s = (rule.t[i] + 1)/2;
            const double xi = part == 0 ? width*s*s*s : edge[part] + width*s;              // (5845)
            const double weight = kT*width*rule.w[i]/2*(part == 0 ? 3*s*s : 1);
            const double E = m + kT*xi;
            const double thermal = spin == 0.5 ? 1/(std::exp(E/kT) + 1) : 1/std::expm1(E/kT);
            const double rate = thermal*wave_sum(spin, scale*E, scale*m, sum.error)/(2*PI*HBAR);   // (5838)
            sum.number += weight*rate;
            sum.power += weight*rate*E;
        }
    }
    return sum;
}

}  // namespace greybody
