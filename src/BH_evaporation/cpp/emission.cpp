// Emission of a black hole, one spin state of each particle.   Usage: emission MASS_KG [POINTS]
#include "emission.hpp"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const double M = argc > 1 ? std::atof(argv[1]) : 0;
    const int points = argc > 2 ? std::atoi(argv[2]) : 60;
    if (!(M > 0) || points < 2) {
        std::fprintf(stderr, "Usage: emission MASS_KG [POINTS]\n");
        return 2;
    }
    struct Particle { const char* name; double spin, mass; };
    const Particle list[] = {{"neutral pion", 0, 0.1349768}, {"massless neutrino", 0.5, 0}, {"electron", 0.5, 0.51099895e-3},
                             {"muon", 0.5, 0.1056583755}, {"photon", 1, 0}, {"graviton", 2, 0}};
    std::printf("particle,spin,mass_GeV,number_per_s,GeV_per_s,error\n");
    for (const Particle& p : list) {
        const auto e = greybody::emission(p.spin, M, p.mass, points);
        std::printf("%s,%g,%.17g,%.17g,%.17g,%.1e\n", p.name, p.spin, p.mass, e.number, e.power, e.error);
    }
}
