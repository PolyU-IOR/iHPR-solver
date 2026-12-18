#pragma once
#include "../common/point.cuh"
#include "order_ideal.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

// Order arcs contribute exactly two coefficients each. Use only dimensions
// to bound the initial work, and check the entire incidence on the GPU.
inline bool order_ideal(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s,
                        double limit) {
    int n = raw.n, m = raw.m;
    if (n < 4096 || n > 1000000 || m < 2 * n || m > 16 * n + ihpr_order::sides ||
        raw.A->numElements < 2LL * (m - ihpr_order::sides) ||
        raw.A->numElements > 2LL * m + ihpr_order::width * n)
        return false;
    size_t available = 0, total = 0;
    ihpr_device::checked(cudaMemGetInfo(&available, &total));
    if (640ULL * n + 40ULL * m + (size_t(1) << 30) > available) return false;
    Buffer<double> x(n), y(m), z(n);
    if (!ihpr_order::refine(raw, tol, limit, x.p, y.p, z.p, s)) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, n, m);
    return true;
}

} // namespace ihpr_cert
