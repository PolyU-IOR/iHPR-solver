#pragma once
#include "../common/point.cuh"
#include "lift.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

// A unit-cost center must pay for one to four distinct zero-cost
// leaves. Reject other costs and boxes before creating the incidence data.
struct BoxCounts {
    unsigned positive, negative;
};

__global__ void unit_boxes(const double *cost, const double *lo, const double *hi, int n,
                           BoxCounts *counts) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = j < n;
    double c = active ? cost[j] : 0.;
    bool bad = active && ((c != 0. && c != 1.) || lo[j] != 0. || hi[j] != 1.);
    int a = __popc(__ballot_sync(0xffffffffu, c == 1.));
    int b = __popc(__ballot_sync(0xffffffffu, bad));
    if (!(threadIdx.x & 31)) {
        if (a) atomicAdd(&counts->positive, unsigned(a));
        if (b) atomicAdd(&counts->negative, unsigned(b));
    }
}

inline bool shared_walks(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s) {
    Buffer<BoxCounts> counts(1);
    counts.fill(1);
    unit_boxes<<<ihpr_device::blocks(raw.n), ihpr_device::nt>>>(raw.c, raw.l, raw.u, raw.n, counts.p);
    const auto c = counts.get();
    const long long centers = c.positive, leaves = raw.n - centers;
    if (c.negative || centers < 1 || leaves < centers || leaves > 4 * centers || raw.m < leaves + 2 ||
        raw.A->numElements >= 2LL * (raw.n + leaves))
        return false;

    ihpr_star::Prepared p;
    if (!p.init(raw)) return false;
    ihpr_star::walks::Network w;
    if (!w.init(p)) return false;
    ihpr_star::walks::Master u;
    bool pass = u.init(w) && u.run(w);
    if (!pass) return false;
    ihpr_star::walks::Certificate cert;
    if (!cert.lift(p.g, w, u, int(raw.A->numElements))) return false;
    const auto v = hprlp::row_sparsify::validate_device(&raw, cert.x.p, cert.y.p, cert.z.p);
    s = v.summary;
    bool good = v.summary.lifted.passes(tol);
    if (!good) return false;
    ihpr_cert::publish(r, s, cert.x.p, cert.y.p, cert.z.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
