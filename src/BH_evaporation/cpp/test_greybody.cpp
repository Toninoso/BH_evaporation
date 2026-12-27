// Compare greybody.hpp with the stored precise values.   Usage: test_greybody DATA_FOLDER
#include "greybody.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Wave { double spin, x, mu, ell; int sign; double exact; };

static std::vector<Wave> read(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open " + path);
    std::string line, cell;
    auto split = [&](const std::string& text) {
        std::vector<std::string> cells;
        std::stringstream s(text);
        while (std::getline(s, cell, ',')) {
            while (!cell.empty() && cell.back() == '\r') cell.pop_back();
            cells.push_back(cell);
        }
        return cells;
    };
    std::getline(file, line);
    const auto names = split(line);
    std::vector<Wave> waves;
    while (std::getline(file, line)) {
        const auto cells = split(line);
        std::map<std::string, double> v = {{"spin", 0}, {"sign", 1}};      // the scalar set has no such columns
        for (size_t i = 0; i < cells.size(); ++i)
            if (names[i] != "case") v[names[i]] = std::strtod(cells[i].c_str(), nullptr);
        waves.push_back({v["spin"], v["x"], v["mu"], v["ell"], int(v["sign"]), v["Gamma"]});
    }
    return waves;
}

int main(int argc, char** argv) try {
    const std::string folder = argc > 1 ? argv[1] : "../data";
    bool good = true;
    for (const char* name : {"reference_scalar.csv", "reference_random.csv"}) {
        const auto waves = read(folder + "/" + name);
        double worst = 0;
        int low = 0, doubtful = 0;
        for (const Wave& w : waves) {
            const auto r = greybody::transmission(w.spin, w.x, w.mu, w.ell, w.sign);
            const double error = std::abs(r.Gamma/w.exact - 1);
            if (!(error <= worst)) worst = error;                          // also keeps a nan
            low += error > r.error;
            doubtful += !(r.error <= 1e-8);
        }
        const bool ok = !waves.empty() && worst <= 1e-8;                   // (5842)
        good &= ok;
        std::printf("  %s  %-22s %5zu waves   worst %.1e   limit 1e-08   estimate too small: %d   doubtful: %d\n",
                    ok ? "pass" : "FAIL", name, waves.size(), worst, low, doubtful);

        const int repeat = 1 + 20000/int(waves.size() + 1);
        double sum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (int k = 0; k < repeat; ++k)
            for (const Wave& w : waves) sum += greybody::transmission(w.spin, w.x, w.mu, w.ell, w.sign).Gamma;
        const std::chrono::duration<double> t = std::chrono::steady_clock::now() - start;
        std::printf("        time per wave on one core: %.1f microseconds   (check sum %.6f)\n",
                    1e6*t.count()/repeat/waves.size(), sum/repeat);
    }
    int refused = 0;                                                       // wrong input must be refused
    const double bad[][4] = {{0, 0.1, 0.2, 0}, {1, 0.5, 0.1, 1}, {2, 0.5, 0, 1}, {0.5, 0.5, 0, 1}, {0, -1, 0, 0}, {0, NAN, 0, 0}};
    for (const auto& b : bad)
        try { greybody::transmission(b[0], b[1], b[2], b[3]); } catch (const std::invalid_argument&) { ++refused; }
    good &= refused == 6;
    std::printf("  %s  wrong input refused in %d of 6 cases\n", refused == 6 ? "pass" : "FAIL", refused);
    std::puts(good ? "  All passed" : "  SOMETHING FAILED");
    return good ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
}
