// Plain C interface to greybody.hpp for Python and other languages.
#include "greybody.hpp"

#include <atomic>
#include <thread>
#include <vector>

// Solve n waves on several threads (0 = all cores). out holds five numbers per wave:
// Gamma, Reflection, error estimate, radius, steps. Waves with invalid input get nan.
extern "C" void greybody_transmission(long long n, const double* spin, const double* x, const double* mu,
                                      const double* ell, const int* sign, double tol, int threads, double* out) {
    constexpr long long BLOCK = 16;               // waves handed out at a time
    std::atomic<long long> next{0};
    auto work = [&] {
        for (long long first; (first = next.fetch_add(BLOCK)) < n;)
            for (long long i = first; i < std::min(first + BLOCK, n); ++i) {
                greybody::Result r{NAN, NAN, INFINITY, NAN, 0};
                try {
                    r = greybody::transmission(spin[i], x[i], mu[i], ell[i], sign[i], tol);
                } catch (const std::invalid_argument&) {
                }
                double* o = out + 5*i;
                o[0] = r.Gamma, o[1] = r.Reflection, o[2] = r.error, o[3] = r.radius, o[4] = r.steps;
            }
    };
    long long count = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
    count = std::min(count, (n + BLOCK - 1)/BLOCK);
    std::vector<std::thread> pool;
    for (long long t = 1; t < count; ++t) pool.emplace_back(work);
    work();                                       // this thread works too
    for (auto& t : pool) t.join();
}
