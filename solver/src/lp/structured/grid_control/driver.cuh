#pragma once
#include "green.cuh"
#include "exchange.cuh"
#include "grouped.cuh"

namespace ihpr_grid {
inline bool plausible(const LP_info_cpu *lp) {
    // Necessary sparsity and size envelope for a bounded GPU workspace.
    return lp && lp->A && lp->A->rowPtr && lp->n > 32 && lp->n <= 600000 && lp->m > 0 && lp->m <= 3000000 &&
           lp->A->numElements >= 3LL * lp->n && lp->A->numElements <= 10LL * lp->n &&
           lp->A->numElements <= 5LL * lp->m;
}

inline bool recover_boundary(const LP_info_gpu &lp, double tol, Seed &seed, Buffer<double> &box_out,
                             hprlp::row_sparsify::Validation &quality, bool allow_exchange,
                             bool &exchanged) {
    Topology graph;
    if (!graph.inspect(lp)) {
        return false;
    }
    Grid g = graph.g;
    ihpr_time::route(g.multi ? "grouped_boundary" : "boundary_epigraph");
    int d = g.k + 1, l = g.nc;
    size_t avail = 0, capacity = 0;
    checked(cudaMemGetInfo(&avail, &capacity));
    size_t bytes =
        sizeof(double) * (size_t(d) * (2ULL * g.N + 2ULL * l + 2ULL * d) + 30ULL * (g.n + g.m) + 10ULL * l);
    if (bytes + (size_t(2) << 30) > avail) return false;
    Handles b;
    b.init();
    Green green;
    if (!green.factor(g, b)) return false;
    Buffer<double> field(size_t(g.N) * d);
    green.solve(g, b, g.forcing, d, field.p);
    Buffer<double> G(size_t(l) * d), h(l), z(d + (g.multi ? g.n : 0)), p(l);
    assemble<<<blocks(l * d), nt>>>(g, field.p, G.p, h.p);
    if (graph.meta.get().failed) return false;
    if (g.multi) {
        if (!grouped::minimize(b, g, G.p, h.p, z.p, p.p)) return false;
    } else {
        exchanged = allow_exchange && ihpr_time::attempt("constraint_generation",
            [&]{ return exchange(b, g, G.p, h.p, z.p, p.p); });
        if (graph.meta.get().failed) return false;
        if (!exchanged && !ihpr_time::attempt("full_epigraph",
            [&]{ return minimize(b, g, G.p, h.p, z.p, p.p); })) return false;
    }

    ihpr_time::Span recovery(ihpr_time::Recovery);
    seed.x.allocate(g.n);
    seed.y.allocate(g.m);
    seed.y.fill(g.m);
    Buffer<double> state(g.N), box(g.n), local(g.n), dual_rhs(g.N), adj(g.N);
    box.fill(g.n);
    local.fill(g.n);
    dual_rhs.fill(g.N);
    checked(cudaMemcpy(state.p, field.p, sizeof(double) * g.N, cudaMemcpyDeviceToDevice));
    const double one = 1;
    checked(cublasDgemv(b.bl, CUBLAS_OP_N, g.N, g.k, &one, field.p + g.N, g.N, z.p, 1, &one, state.p, 1));
    recover_field<<<blocks(g.n), nt>>>(g, z.p, state.p, seed.x.p);
    recover_prices<<<blocks(g.nc), nt>>>(g, p.p, seed.y.p, box.p, local.p);
    adjoint_rhs<<<blocks(g.n), nt>>>(g, local.p, dual_rhs.p);
    green.solve(g, b, dual_rhs.p, 1, adj.p);
    recover_adjoint<<<blocks(g.n), nt>>>(g, adj.p, local.p, seed.y.p);
    checked(cudaGetLastError());
    auto validation = hprlp::row_sparsify::validate_device(&lp, seed.x.p, seed.y.p, box.p);
    const bool good = validation.summary.lifted.passes(tol);
    if (good) {
        quality = validation;
        box_out.swap(box);
    }
    return good;
}

// Rebuild on the full constraint set if a restricted optimum fails any
// original-model test. All attempted work is timed on the same clock.
inline bool reduce_model(const LP_info_gpu &lp, double tol, Seed &seed, Buffer<double> &box,
                         hprlp::row_sparsify::Validation &quality) {
    bool exchanged = false;
    if (recover_boundary(lp, tol, seed, box, quality, true, exchanged)) return true;
    if (!exchanged) return false;
    seed.x.reset();
    seed.y.reset();
    return recover_boundary(lp, tol, seed, box, quality, false, exchanged);
}
} // namespace ihpr_grid
