#pragma once
#include "../common/point.cuh"
#include "equitable.cuh"
#include "border_start.cuh"
#include "short_newton.cuh"
#include "ray_newton.cuh"
#include "zero_face.cuh"
#include <chrono>

namespace ihpr_cert {
using ihpr_device::Buffer;

__global__ void positive_equalities(int n, int m, const double *l, const double *u, const double *b,
                                    const double *h, int *bad) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    bool reject = (j < n && (l[j] != 0. || !(u[j] > 0. && isinf(u[j])))) ||
                  (j < m && (b[j] != h[j] || !isfinite(b[j])));
    unsigned mask = __ballot_sync(0xffffffffu, reject);
    if (mask && !(threadIdx.x & 31)) atomicExch(bad, 1);
}

// Only the full point on the original model can terminate either Newton path.
template <bool grouped>
inline bool structural_newton(const LP_info_gpu &raw, double tol, HPRLP_results &r,
                              HPRLP_solution_summary &s, double budget) {
    namespace ip = ihpr_newton;
    const auto begin = std::chrono::steady_clock::now();
    auto expired = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >= budget;
    };
    ip::quotient::Reduction Q;
    ip::WorkingCopy model;
    if constexpr (grouped) {
        if (!Q.reduce(raw) || expired() || !model.scale(Q.small)) return false;
    } else {
        // Filter on aspect ratio and storage before duplicating the raw matrix.
        if (raw.m < 32 || raw.n < 2LL * raw.m || raw.n > 4000000 || !raw.A ||
            raw.A->numElements < 4LL * raw.n || raw.A->numElements > 40000000)
            return false;
        Buffer<int> bad(1);
        bad.fill(1);
        positive_equalities<<<ihpr_device::blocks(raw.n), ihpr_device::nt>>>(raw.n, raw.m, raw.l, raw.u,
                                                                             raw.AL, raw.AU, bad.p);
        if (bad.get() || !model.scale<true>(raw)) return false;
    }
    std::conditional_t<grouped, ip::Guarded, ip::border::Solver> newton;
    auto &d = model.d;
    if (!newton.setup(d)) return false;
    if constexpr (!grouped) ip::border::least_start(newton);
    ip::Buffer<double> X(d.n), Y(d.m), Z(d.n), x(raw.n), y(raw.m), z(raw.n);
    bool valid = false;
    for (int k = 1; k <= (grouped ? 65 : 190) && !expired(); ++k) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        if (newton.update(grouped && k == 1)) return false;
        if (k % 5) continue;
        newton.point(X.p, Y.p, Z.p);
        model.restore(X.p, Y.p, Z.p);
        if constexpr (grouped)
            Q.expand(raw, X.p, Y.p, Z.p, x.p, y.p, z.p);
        else {
            X.swap(x);
            Y.swap(y);
            Z.swap(z);
        }
        const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
        if (!v.summary.lifted.passes(tol)) continue;
        s = v.summary;
        valid = true;
        break;
    }
    if (!valid || expired()) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

inline bool sparse_batches(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s,
                           double budget) {
    namespace sn = ihpr_newton;
    namespace f = ihpr_newton::forest;
    if (!f::plausible(raw)) return false;
    const auto begin = std::chrono::steady_clock::now();
    auto expired = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >= budget;
    };
    sn::WorkingCopy model;
    if (!model.scale(raw) || expired()) return false;
    sn::vanish::Chain chain;
    chain.init(raw, model, 16);
    if (expired()) return false;
    f::Boxed solver;
    if (!solver.setup(model.d, true) || expired()) return false;
    sn::Buffer<double> x(raw.n), y(raw.m), z(raw.n);
    bool valid = false;
    for (int k = 1; k <= 180 && !expired(); k++) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        if (solver.update(k == 1)) return false;
        if (k % 5) continue;
        solver.point(x.p, y.p, z.p);
        model.restore(x.p, y.p, z.p);
        chain.lift(raw, model.orig, y.p, z.p);
        const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
        if (!v.summary.lifted.passes(tol)) continue;
        s = v.summary;
        valid = true;
        break;
    }
    if (!valid || expired()) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

// The homogeneous cone here is a product of rays and free lines. The
// temporary normalization never changes the original validation problem.
inline bool ray_equalities(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s,
                           double budget) {
    const auto begin = std::chrono::steady_clock::now();
    auto expired = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >= budget;
    };
    ihpr_ray::Engine engine;
    if (!engine.init(raw) || expired()) return false;
    ihpr_device::Buffer<double> x(raw.n), y(raw.m), z(raw.n);
    bool good = false;
    for (int k = 1; k <= 110 && !expired(); k++) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        if (!engine.iterate(k == 1)) return false;
        if (k % 5) continue;
        engine.recover_point(x.p, y.p, z.p);
        const auto check = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
        if (!check.summary.lifted.passes(tol)) continue;
        s = check.summary;
        good = true;
        break;
    }
    if (!good || expired()) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

// Exact pruning on an owned copy of the raw LP. Missing dual entries are
// zero. The original LP, including all eliminated rows, must pass.
inline bool short_rows(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &s,
                       double budget) {
    namespace ip = ihpr_newton;
    const auto begin = std::chrono::steady_clock::now();
    auto expired = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() >= budget;
    };
    ip::ShortRows reduced;
    if (!reduced.build(raw) || expired()) return false;
    const auto &d = reduced.copy.d;
    ip::ColumnBounded newton;
    if (!newton.prepare(d)) return false;
    ip::Buffer<double> x(raw.n), y(raw.m), z(raw.n), small(d.m);
    bool valid = false;
    for (int k = 1; k <= 145 && !expired(); ++k) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        if (newton.step(k == 1)) return false;
        if (k % 5) continue;
        newton.point(x.p, small.p, z.p);
        reduced.restore(x.p, small.p, z.p, y.p);
        const auto v = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
        if (!v.summary.lifted.passes(tol)) continue;
        s = v.summary;
        valid = true;
        break;
    }
    if (!valid || expired()) return false;
    ihpr_cert::publish(r, s, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}

} // namespace ihpr_cert
