// Dual elimination on the same regularized, infeasible-start box system.
#pragma once
#include "sparse_newton.cuh"

namespace ihpr_newton {
__global__ void active_columns(sparseMatrix A, const double *l, const double *u, double *val) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < A.numElements) {
        int j = A.colIndex[k];
        val[k] = l[j] == u[j] ? 0. : A.value[k];
    }
}

__global__ void inverse_metric(Box b, Work w, double *metric) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < b.n) metric[b.m + j] = w.weight[j] == 0. ? 1. : 1. / w.weight[j];
    if (j < b.m) metric[j] = 1. / w.weight[b.n + j];
}

__global__ void weighted_rhs(Box b, Work w, const double *metric, double *r) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.m) return;
    w.rhs[i] = w.trial[b.n + i] - w.rhs[i];
    r[i] = w.rhs[i] * metric[i];
}

__global__ void primal_rhs(Box b, Work w, const double *metric, double *r) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b.n) return;
    r[j] = w.weight[j] > 0. ? fma(w.scaled[j], metric[b.m + j], r[j]) : 0.;
}

__global__ void primal_direction(Box b, Work w, double *dx) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b.n) return;
    w.scaled[j] = w.weight[j] > 0. ? dx[j] : 0.;
    w.atdy[j] = 0.;
}

__global__ void dual_direction(Box b, Work w, const double *metric) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.m) w.dy[i] = (w.rhs[i] - w.dy[i]) * metric[i];
}

struct ColumnBounded : BoundedModel<dss::Pattern, dss::Factor> {
    // These buffers have to outlive the numerical phase.
    Buffer<double> val, metric_inv, primal, crhs;

    void assemble_metric() {
        AT.run(w.y, w.aty);
        stationarity<false><<<blocks(size), nt>>>(b, w, stats.p, rho, delta);
        inverse_metric<<<blocks(std::max(b.n, b.m)), nt>>>(b, w, metric_inv.p);
        checked(cudaGetLastError());
        pat.update(metric_inv.p);
    }

    bool prepare(const LP_info_gpu &a, bool use_amd = false) {
        if (!a.A || !a.AT || !a.A->colIndex || !a.A->value || !a.A->rowPtr || a.A->numElements <= 0 ||
            a.A->numElements > 40000000)
            return false;
        sparseMatrix AT = *a.A;
        val.allocate(AT.numElements);
        active_columns<<<blocks(AT.numElements), nt>>>(AT, a.l, a.u, val.p);
        checked(cudaGetLastError());
        AT.value = val.p;
        LP_info_gpu view{};
        view.A = a.AT;
        view.AT = &AT;
        view.n = a.m;
        view.m = a.n;
        if (!pat.build(view)) return false;
        allocate(a);
        metric_inv.allocate(size);
        primal.allocate(a.n);
        crhs.allocate(a.n);
        assemble_metric();
        if (stats.get().bad) return false;
        fac.setup(pat, primal.p, crhs.p, use_amd);
        return fac.analyze();
    }

    template <bool correct> void run_column() {
        if (correct) {
            stationarity<true><<<blocks(size), nt>>>(b, w, stats.p, rho, delta);
            checked(cudaGetLastError());
        }
        // Keep constant columns in A*v, masking them only for the directions.
        A.run(w.a.v, w.rhs);
        weighted_rhs<<<blocks(b.m), nt>>>(b, w, metric_inv.p, w.dy);
        checked(cudaGetLastError());
        AT.run(w.dy, crhs.p);
        primal_rhs<<<blocks(b.n), nt>>>(b, w, metric_inv.p, crhs.p);
        checked(cudaGetLastError());
        fac.solve();
        primal_direction<<<blocks(b.n), nt>>>(b, w, primal.p);
        checked(cudaGetLastError());
        A.run(w.scaled, w.dy);
        dual_direction<<<blocks(b.m), nt>>>(b, w, metric_inv.p);
        direction<correct><<<blocks(size), nt>>>(b, w, stats.p, rho);
        checked(cudaGetLastError());
    }

    int step(bool first) {
        if (!first) {
            checked(cudaMemset(stats.p, 0, sizeof(Stats)));
            assemble_metric();
        }
        fac.factor(first);
        int flag = fac.info();
        if (flag) return flag;
        run_column<false>();
        predict_gap<<<blocks(size), nt>>>(b, w, stats.p);
        center<<<1, 1>>>(stats.p);
        checked(cudaGetLastError());
        run_column<true>();
        advance<<<blocks(size), nt>>>(b, w, stats.p);
        checked(cudaGetLastError());
        return -stats.get().bad;
    }
};
} // namespace ihpr_newton
