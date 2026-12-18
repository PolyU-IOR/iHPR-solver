#pragma once
#include "../common/point.cuh"
#include "prices.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

// Try one common flow and lift all prices, including actual narrow bounds.
// No reduction can finish without a full original-model certificate.
inline bool scenario(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s,
                     double limit) {
    namespace sc = ihpr_scenarios;
    const auto start = std::chrono::steady_clock::now();
    auto expired = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= limit;
    };
    sc::Structure a;
    sc::Graph g;
    sc::Certificate v;
    if (!a.build(raw) || expired() || !g.solve(a) || expired() || !v.lift(a, g) || expired()) return false;
    auto test = hprlp::row_sparsify::validate_device(&raw, v.x.p, v.y.p, v.z.p);
    if (!test.summary.lifted.passes(tol) || expired()) return false;
    s = test.summary;
    ihpr_cert::publish(r, s, v.x.p, v.y.p, v.z.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
