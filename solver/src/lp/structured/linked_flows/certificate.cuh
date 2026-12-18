#pragma once
#include "../common/point.cuh"
#include "lift.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

// Project a product of unit-flow networks coupled by observed arcs.
// All reductions, pricing, restricted solves, and recovery are charged.
// The projected subproblem alone cannot certify optimality.
inline bool linked_flows(const LP_info_gpu &raw, double tol, HPRLP_results &r,
                         HPRLP_solution_summary &summary, double budget) {
    namespace t = ihpr_transit;
    if (raw.n < raw.m || raw.n > 1000000 || raw.m < 1 || raw.m > 500000) return false;
    const auto begin = std::chrono::steady_clock::now();
    auto expired = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >= budget;
    };
    t::Network net;
    t::closures::List cuts;
    t::matrix::Model model;
    t::pricing::Pilot pilot;
    if (!net.init(raw) || expired() || !cuts.init(net) || expired() || !model.init(net, cuts) ||
        !pilot.init(model) || expired())
        return false;
    bool ready = false;
    for (int k = 0; k < 10 && !expired(); k++) {
        ihpr_time::Span iteration_time(ihpr_time::Exchange);
        t::restriction::Select sel;
        if (!sel.init(pilot, k ? -1.e-6 : .14, k ? -1.e-7 : .036)) return false;
        t::restriction::Block block;
        block.fill(pilot, sel.p);
        t::interior::Newton solve;
        if (!solve.run(pilot, block)) return false;
        if (sel.p.m == pilot.h.ry && sel.p.n == pilot.h.rx) {
            ready = true;
            break;
        }
    }
    if (!ready || expired()) return false;
    t::Buffer<double> x(raw.n), y(raw.m), z(raw.n);
    t::lifting::Recovery rec;
    if (!rec.run(net, cuts, model, pilot, x.p, y.p, z.p) || expired()) return false;
    const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    if (!v.summary.lifted.passes(tol)) return false;
    summary = v.summary;
    const auto &s = summary;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
