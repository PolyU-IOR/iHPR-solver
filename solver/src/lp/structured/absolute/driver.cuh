#pragma once
#include "../common/point.cuh"
#include "repair.cuh"

namespace ihpr_lad {
inline bool certify(const LP_info_gpu &lp, double tol, HPRLP_results &r, HPRLP_solution_summary &summary) {
    Seed seed;
    const int m = lp.m / 4, k = lp.n - 2 * m - 1;
    if (!plausible(&lp) || !lp.A->colIndex || !lp.A->value || !lp.l || !lp.u || !lp.AL || !lp.AU || !lp.c)
        return false;
    size_t available = 0, total = 0;
    checked(cudaMemGetInfo(&available, &total));
    if (available < (size_t(1) << 30) + size_t(m) * k * 80) return false;
    const auto started = std::chrono::steady_clock::now();
    cudaStream_t stream = nullptr;
    State s{};
    s.m = m;
    s.k = k;
    // State and Input are non-owning kernel views. Allocate factorization
    // storage only after the incidence and capacity proof succeeds.
    Buffer<double> target(m);
    Buffer<Row> rows(m);
    Buffer<Col> columns(k);
    Buffer<Stats> stats(1);
    Buffer<double> design(m * k);
    s.bz = target.p;
    s.rows = rows.p;
    s.cols = columns.p;
    s.stats = stats.p;
    s.B = design.p;
    Buffer<Binding> bindings(lp.n);
    Buffer<int> cap(1);
    Input d{lp.n,  lp.m, lp.A->rowPtr, lp.A->colIndex, lp.A->value, lp.AL,
            lp.AU, lp.l, lp.u,         lp.c,           bindings.p,  cap.p};
    stats.fill_all();
    design.fill_all();
    Stats h{};
    auto read = [&] {
        checked(cudaGetLastError());
        checked(cudaMemcpy(&h, s.stats, sizeof(h), cudaMemcpyDeviceToHost));
        return !h.fail;
    };
    int nr = blocks(m);
    classify<<<1, 1>>>(s, d);
    if (!read()) return false;
    identify<<<blocks(d.m), N>>>(s, d);
    if (!read()) return false;
    order_rows<<<1, 1>>>(s, d);
    if (!read()) return false;
    assemble<<<nr, N>>>(s, d);
    if (!read()) return false;

    const int ld = m + k;
    Buffer<double> weighted_design(ld * k), tau(k), rhs(m), product(m), delta(k);
    Buffer<int> solver_info(1);
    int *info = solver_info.p;
    s.WB = weighted_design.p;
    s.tau = tau.p;
    s.rhs = rhs.p;
    s.prod = product.p;
    s.dx = delta.p;
    ihpr_device::Handles handles;
    auto &factor = handles.dn;
    auto &blas = handles.bl;
    if (cusolverDnCreate(&factor) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(factor, stream) != CUSOLVER_STATUS_SUCCESS ||
        cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS)
        return false;
    Buffer<double> right_vectors(k * k), left_vectors(m * k), singular_values(k), step(k);
    Buffer<int> numerical_rank(1);
    s.vt = right_vectors.p;
    s.rot = left_vectors.p;
    s.singular = singular_values.p;
    s.step = step.p;
    s.rank = numerical_rank.p;
    int scratch = 0;
    if (cusolverDnDgeqrf_bufferSize(factor, ld, k, s.WB, ld, &scratch) != CUSOLVER_STATUS_SUCCESS)
        return false;
    int svwork = 0;
    if (cusolverDnDgesvd_bufferSize(factor, m, k, &svwork) != CUSOLVER_STATUS_SUCCESS) return false;
    Buffer<double> workspace(std::max({scratch, svwork, 1}));
    double *work = workspace.p;
    const double one = 1, minus = -1, zero = 0;
    CUDA_CHECK(cudaMemcpyAsync(s.WB, s.B, m * k * sizeof(double), cudaMemcpyDeviceToDevice, stream));
    if (cusolverDnDgesvd(factor, 'S', 'A', m, k, s.WB, m, s.singular, s.rot, m, s.vt, k, work, svwork,
                         nullptr, info) != CUSOLVER_STATUS_SUCCESS)
        return false;
    int svinfo = 0, rank = k;
    CUDA_CHECK(cudaMemcpyAsync(&svinfo, info, sizeof(int), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(s.rank, &rank, sizeof(int), cudaMemcpyHostToDevice, stream));
    whiten<<<(m * k + N - 1) / N, N, 0, stream>>>(s);
    CUDA_CHECK(cudaMemcpyAsync(&rank, s.rank, sizeof(int), cudaMemcpyDeviceToHost, stream));
    if (!read() || svinfo || rank < 1) return false;
    // Minimum norm least-squares origin. The residual is recomputed in
    // physical coordinates with compensation before entering the IPM.
    checked(cublasDgemv(blas, CUBLAS_OP_T, m, k, &one, s.rot, m, s.bz, 1, &zero, s.step, 1));
    checked(cublasDgemv(blas, CUBLAS_OP_T, k, k, &one, s.vt, k, s.step, 1, &zero, s.dx, 1));
    origin<<<1, N>>>(s);
    if (!read()) return false;
    init<<<nr, N>>>(s);
    if (!read()) return false;
    int it = 0;
    seed.x.allocate(d.n);
    seed.y.allocate(d.m);
    Buffer<double> z(d.n), weight(ld), post(ld);
    Repair repair{weight.p, post.p, seed.x.p, seed.y.p, z.p};
    int lwork = 0;
    checked(cusolverDnDormqr_bufferSize(factor, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, ld, 1, k, s.WB, ld, s.tau,
                                        post.p, ld, &lwork));
    Buffer<double> scratch2(std::max(1, lwork));
    auto physical = [&]() {
        auto v = hprlp::row_sparsify::validate_device(&lp, seed.x.p, seed.y.p, z.p);
        auto &a = v.summary;
        bool good = v.summary.lifted.passes(tol);
        if (!good) return false;
        summary = a;
        ihpr_cert::publish(r, summary, seed.x.p, seed.y.p, z.p, d.n, d.m);
        return true;
    };
    int attempted = 0;
    for (; it < 80; ++it) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        int failure = 0;
        for (int pass = 0; pass < 2; ++pass) {
            row_system<<<nr, N, 0, stream>>>(s, pass != 0);
            if (!pass) {
                weighted<<<(ld * k + N - 1) / N, N, 0, stream>>>(s);
            }
            add_diagonal<<<1, N, 0, stream>>>(s, pass != 0);
            checked(cublasDgemv(blas, CUBLAS_OP_N, k, k, &one, s.vt, k, s.dx, 1, &zero, s.step, 1));
            checked(cublasDgemv(blas, CUBLAS_OP_T, m, k, &minus, s.rot, m, s.rhs, 1, &one, s.step, 1));
            if (!pass) {
                audit_gradient<<<k, N, 0, stream>>>(s);
                if (ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDgeqrf(factor, ld, k, s.WB, ld, s.tau, work, scratch, info); }) !=
                    CUSOLVER_STATUS_SUCCESS)
                    return false;
                CUDA_CHECK(cudaMemcpyAsync(&failure, info, sizeof(int), cudaMemcpyDeviceToHost, stream));
            }
            if (ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, k, s.WB, ld,
                            s.step, 1); }) != CUBLAS_STATUS_SUCCESS ||
                ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, k, s.WB, ld,
                            s.step, 1); }) != CUBLAS_STATUS_SUCCESS ||
                cublasDgemv(blas, CUBLAS_OP_T, k, k, &one, s.vt, k, s.step, 1, &zero, s.dx, 1) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasDgemv(blas, CUBLAS_OP_N, m, k, &one, s.rot, m, s.step, 1, &zero, s.prod, 1) !=
                    CUBLAS_STATUS_SUCCESS)
                return false;
            direction<<<nr, N, 0, stream>>>(s);
            lengths<<<1, N, 0, stream>>>(s, pass != 0);
        }
        if (!read() || failure) {
            return false;
        }
        if (h.mu < 3e-7 && h.residual < 1e-5 && attempted < 8) {
            ++attempted;
            seed.x.fill(d.n);
            seed.y.fill(d.m);
            z.fill(d.n);
            recover_core<<<1, N>>>(s, d, seed.x.p, z.p);
            recover<<<nr, N>>>(s, d, seed.x.p, seed.y.p);
            checked(cudaGetLastError());
            if (physical()) return true;
            if (!project_dual(s, repair, factor, blas, info, work, scratch, scratch2.p, lwork) || !read())
                return false;
            if (physical()) return true;
        }
        if (attempted >= 8 ||
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() > 2.)
            break;
        advance<<<nr, N, 0, stream>>>(s);
        if (!read()) return false;
    }
    return false;
}
} // namespace ihpr_lad
