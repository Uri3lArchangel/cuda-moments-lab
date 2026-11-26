#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define MOMENTS_HD __host__ __device__
#else
#define MOMENTS_HD
#endif

struct Moments {
    std::uint64_t count;
    double mean;
    double m2;  // Sum of squared deviations from the mean.
};

MOMENTS_HD inline Moments combine(Moments left, Moments right) {
    if (!left.count) return right;
    if (!right.count) return left;
    const auto count = left.count + right.count;
    const double delta = right.mean - left.mean;
    const double weight = static_cast<double>(right.count) / count;
    return {count, left.mean + delta * weight,
            left.m2 + right.m2 + delta * delta * left.count * weight};
}

#undef MOMENTS_HD
