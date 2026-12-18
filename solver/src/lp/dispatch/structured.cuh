#pragma once
// Original-model presolve dispatch. The order is part of the solver policy.
// Each route owns its scratch, restores original coordinates and may only
// return success after checking the unreduced model. Declining a route leaves
// the upload available to the next route or to ordinary GPU presolve.
#include "../presolve/gpu_presolver_variants.h"
#include "../../common/certificate.hpp"
#include "../structured/absolute/driver.cuh"
#include "../structured/pricing/assignment_price.cuh"
#include "../structured/pricing/packing_moment.cuh"
#include "../structured/hinge/newton.cuh"
#include "../structured/pricing/box_line.cuh"
#include "../structured/marginals/newton.cuh"
#include "../structured/marginals/band.cuh"
#include "../structured/pricing/order_certificate.cuh"
#include "../structured/pricing/shared_budget.cuh"
#include "../structured/grid_control/certificate.cuh"
#include "../structured/paths/certificate.cuh"
#include "../structured/shared_walks/certificate.cuh"
#include "../structured/covering/certificate.cuh"
#include "../structured/linked_flows/certificate.cuh"
#include "../structured/scenarios/certificate.cuh"
#include "../structured/newton/certificates.cuh"
#include "../structured/paired_flows/driver.cuh"

namespace ihpr_cert {
using ihpr_device::Buffer;

// A light GPU-only support count avoids constructing large auxiliary
// arrays on multi-price objectives. No ordering restrictions on variables.
struct Costs {
    unsigned positive, negative;
};

__global__ void support(const double *c, int n, Costs *a) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double t = j < n ? c[j] : 0.;
    int p = __popc(__ballot_sync(0xffffffffu, t > 0.));
    int q = __popc(__ballot_sync(0xffffffffu, t < 0.));
    if (!(threadIdx.x & 31)) {
        if (p) atomicAdd(&a->positive, unsigned(p));
        if (q) atomicAdd(&a->negative, unsigned(q));
    }
}

inline bool try_original_model(const LP_info_cpu *model, const LP_info_gpu &raw,
                               const HPRLP_parameters *param, HprlpGpuPresolveTerminal &terminal) {
    if (!param || !model || !raw.A || !raw.A->rowPtr || !raw.c || raw.n <= 0 || raw.m <= 0 ||
        raw.n >= (1 << 29) || raw.m >= (1 << 29))
        return false;
    ihpr_time::Span structural(ihpr_time::Structure);
    const auto tol = param->stop_tol;
#include "../presolve/unit_screen.inc.cu"
    // Each local timeout is also capped by the requested time limit.
    const auto seconds = [param](double cap) { return std::min(cap, double(param->time_limit)); };
    HPRLP_results r{};
    HPRLP_solution_summary s{};
    const char *route = nullptr;
    try {
        if (ihpr_lad::plausible(model) && ihpr_time::attempt("boxed LAD", [&]{ return ihpr_lad::certify(raw, tol, r, s); })) route = "boxed LAD";
        if (!route && ihpr_hinge::plausible(model) && ihpr_time::attempt("bounded hinge regression", [&]{ return ihpr_hinge::certify(raw, tol, r, s, seconds(2.)); }))
            route = "bounded hinge regression";
        if (!route && ihpr_marginal::plausible(raw) && ihpr_time::attempt("marginal identities", [&]{ return ihpr_marginal::certify(raw, tol, r, s, seconds(2.)); }))
            route = "marginal identities";
        if (!route && ihpr_grid::plausible(model) && ihpr_time::attempt("boundary", [&]{ return boundary(raw, tol, r, s); })) route = "boundary";
        bool budget = ihpr_budget::plausible(model);
        bool assignment = ihpr_assignment::plausible(model);
        bool packing = ihpr_packing::plausible(model);
        bool line = raw.m >= raw.n && raw.n >= 1024 && raw.m <= 4000000;
        if (!route && (budget || assignment || packing || line)) {
            Buffer<Costs> totals(1);
            totals.fill(1);
            support<<<ihpr_device::blocks(raw.n), ihpr_device::nt>>>(raw.c, raw.n, totals.p);
            const auto count = totals.get();
            if (line && count.negative == 0 && count.positive > 0 && count.positive <= 16 &&
                ihpr_time::attempt("marginal epigraph", [&]{ return ihpr_band::certify(raw, int(count.positive), tol, r, s, seconds(1.)); }))
                route = "marginal epigraph";
            if (!route && line && count.negative + count.positive > 0 &&
                8LL * (count.negative + count.positive) < raw.n && ihpr_time::attempt("box segment", [&]{ return ihpr_line::certify(raw, tol, r, s); }))
                route = "box segment";
            if (!route && budget && count.negative >= 2 && count.positive <= 1 &&
                ihpr_time::attempt("shared budget", [&]{ return ihpr_budget::certify(raw, tol, r, s); }))
                route = "shared budget";
            if (!route && assignment && count.negative == 0 && count.positive == 1 &&
                ihpr_time::attempt("assignment price", [&]{ return ihpr_assignment::certify(raw, tol, r, s); }))
                route = "assignment price";
            if (!route && packing && count.negative == 0 && count.positive == 1 &&
                ihpr_time::attempt("packing moment", [&]{ return ihpr_packing::certify(raw, tol, r, s, seconds(2.)); }))
                route = "packing moment";
        }
        if (!route && ihpr_time::attempt("order with side constraints", [&]{ return order_ideal(raw, tol, r, s, seconds(2.)); })) route = "order with side constraints";
        if (!route && ihpr_time::attempt("three-incidence projection", [&]{ return triplet(raw, tol, r, s, seconds(3.)); })) route = "three-incidence projection";
        if (!route && ihpr_time::attempt("unit cover", [&]{ return unit_cover(raw, tol, r, s); })) route = "unit cover";
        if (!route && ihpr_time::attempt("scenario network", [&]{ return scenario(raw, tol, r, s, seconds(2.)); })) route = "scenario network";
        if (!route && ihpr_time::attempt("linked flows", [&]{ return linked_flows(raw, tol, r, s, seconds(5.)); })) route = "linked flows";
        if (!route && ihpr_path::plausible(model) && ihpr_time::attempt("separable paths", [&]{ return separable_paths(raw, tol, r, s); }))
            route = "separable paths";
        if (!route && ihpr_star::plausible(model) && ihpr_time::attempt("shared walks", [&]{ return shared_walks(raw, tol, r, s); })) route = "shared walks";
        if (!route && ihpr_star::plausible(model) &&
            ihpr_time::attempt("paired flows", [&]{ return ihpr_star::branching::paired(raw, tol, r, s, seconds(30.)); }))
            route = "paired flows";
        if (!route && ihpr_time::attempt("equitable", [&]{ return structural_newton<true>(raw, tol, r, s, seconds(8.)); })) route = "equitable";
        if (!route && ihpr_time::attempt("block border", [&]{ return structural_newton<false>(raw, tol, r, s, seconds(8.)); })) route = "block border";
        if (!route && ihpr_time::attempt("sparse batches", [&]{ return sparse_batches(raw, tol, r, s, seconds(4.)); })) route = "sparse batches";
        if (!route && ihpr_time::attempt("equality rays", [&]{ return ray_equalities(raw, tol, r, s, seconds(5.)); })) route = "equality rays";
        if (!route && ihpr_time::attempt("signed row Newton", [&]{ return short_rows(raw, tol, r, s, seconds(6.)); })) route = "signed row Newton";
    } catch (const std::exception &e) {
        if (param->print_debug_info) std::cerr << "Structural solve declined: " << e.what() << "\n";
        CUDA_CHECK(cudaDeviceSynchronize());
        return false;
    }
    if (!route) return false;
    ihpr_time::reduced(0,0,0);
    ihpr_time::route(route);
    std::cout << "Presolved (" << route << " certificate) Model: nRow = 0, nCol = 0, nnz = 0" << std::endl;
    print_solver_parameters(param);
    terminal.result = r;
    terminal.summary = s;
    return true;
}
} // namespace ihpr_cert
