#pragma once

#include "moments.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

struct Reference {
    std::uint64_t count;
    long double mean;
    long double m2;
};

// Shift by a sample before summing; this avoids accumulating the large common
// offset even on platforms where long double has the same precision as double.
inline Reference two_pass(const std::vector<double>& data) {
    if (data.empty()) return {};
    const long double base = data.front();
    long double sum = 0, deviations = 0;
    for (double x : data) sum += static_cast<long double>(x) - base;
    const long double mean_delta = sum / data.size();
    for (double x : data) {
        const long double d = (static_cast<long double>(x) - base) - mean_delta;
        deviations += d * d;
    }
    return {data.size(), base + mean_delta, deviations};
}

inline void verify(Moments result, Reference expected) {
    if (result.count != expected.count || !std::isfinite(result.mean) ||
        !std::isfinite(result.m2) || result.m2 < 0)
        throw std::runtime_error("invalid moments");
    constexpr long double eps = std::numeric_limits<double>::epsilon();
    const long double mtol = 4 * eps * std::max(1.0L, std::abs(expected.mean));
    // M2 can accumulate rounding from intermediate means at large offsets.
    const long double vtol = 0.0005L * std::abs(expected.m2);
    if (std::abs(result.mean - expected.mean) > mtol ||
        std::abs(result.m2 - expected.m2) > vtol)
        throw std::runtime_error("moments do not match oracle");
}

template <typename Run>
void check_cases(Run run) {
    run("empty", {});
    run("singleton", {42.0});
    run("constant", std::vector<double>(1025, 1.0e12));
    run("known", {1.0, 3.0, 5.0, 7.0});
    for (const unsigned n : {255, 256, 257, 4099, 300011}) {
        std::vector<double> data(n);
        for (unsigned i = 0; i < n; ++i)
            data[i] = (static_cast<int>((i * 37U) % 997U) - 498) / 16.0;
        run("ordinary", data);
        for (auto& x : data) x += 1.0e12;
        run("large offset", data);
    }
}
