#pragma once
#include "../common/point.cuh"
#include "newton.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

inline bool separable_paths(const LP_info_gpu &raw, double tol, HPRLP_results &r,
                            HPRLP_solution_summary &s) {
    ihpr_path::Workspace w;
    if (!w.init(raw)) return false;
    ihpr_path::master::PriceNewton step;
    if (!step.prepare(w)) return false;
    ihpr_device::Buffer<double> x(raw.n), y(raw.m), z(raw.n);
    bool done = step.iterate(w) && step.recover(w, x.p, y.p, z.p);
    if (!done) return false;
    const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    s = v.summary;
    bool good = v.summary.lifted.passes(tol);
    if (!good) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
