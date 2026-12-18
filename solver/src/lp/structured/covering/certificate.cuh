#pragma once
#include "../common/point.cuh"
#include "exchange.cuh"
#include "three_incidence.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

// Restricted covering IPM with complete dual separation. A certificate is
// useful only if the original, unreduced problem passes the device check.
inline bool triplet(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s,
                    double limit) {
    if (!ihpr_triplet::eligible(raw)) return false;
    int n = raw.n, m = raw.m;
    size_t available = 0, total = 0;
    ihpr_device::checked(cudaMemGetInfo(&available, &total));
    if (100ULL * n + 80ULL * m + (size_t(1) << 29) > available) return false;
    Buffer<double> x(n), y(m), z(n);
    if (!ihpr_triplet::run(raw, x.p, y.p, z.p, limit)) return false;
    const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    s = v.summary;
    bool good = v.summary.lifted.passes(tol);
    if (!good) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, n, m);
    return true;
}

inline bool unit_cover(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s) {
    if (raw.m > 10300 || raw.n < 40LL * raw.m || raw.n < 10000) return false;
    ihpr_cover::Cold prices;
    if (!prices.init(raw) || !prices.fit(raw.m > 5200 ? .011 : .021)) return false;
    ihpr_cover::Engine engine;
    if (!engine.init(prices)) return false;
    ihpr_device::Buffer<double> x(raw.n), y(raw.m), z(raw.n);
    if (!engine.run(x.p, y.p, z.p)) return false;
    const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    s = v.summary;
    bool good = v.summary.lifted.passes(tol);
    if (!good) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
