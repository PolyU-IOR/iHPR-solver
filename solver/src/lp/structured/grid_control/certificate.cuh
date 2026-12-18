#pragma once
#include "../common/point.cuh"
#include "driver.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

inline bool boundary(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s) {
    ihpr_device::Seed seed;
    Buffer<double> box;
    hprlp::row_sparsify::Validation v;
    if (!ihpr_grid::reduce_model(raw, tol, seed, box, v)) return false;
    s = v.summary;
    bool good = v.summary.lifted.passes(tol);
    if (!good) return false;
    ihpr_cert::publish(r, s, seed.x.p, seed.y.p, box.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
