#pragma once
#include "newton.cuh"

namespace ihpr_lad {
// Project the *recovered* dual on the true data. Corrections are cheap
// near an indifference interval, expensive at a saturated price.
struct Repair {
    double *weight, *step;
    double *x, *y, *z;
};

__global__ void measure_slacks(State s, Repair d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.m) {
        const Row &r = s.rows[i];
        d.weight[i] = fmax(1.e-10, r.price - fabs(d.y[r.eq]));
    }
    if (i < s.k) {
        const Col &c = s.cols[i];
        double v = d.z[c.slot], t = d.x[c.slot];
        if (fmin(t - c.lo, c.hi - t) > 1.e-3 && fabs(v) < 1.e-7) d.z[c.slot] = 0.;
        // Allows corrections in the nullspace even when a core variable
        // has no detectable price. Verify the domain and support below.
        d.weight[s.m + i] = fmax(1.e-6, fabs(d.z[c.slot]));
    }
}

__global__ void dual_jacobian(State s, Repair d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int ld = s.m + s.k;
    if (i >= ld * s.k) return;
    const int j = i / ld, t = i % ld;
    s.WB[i] = (t < s.m ? s.B[t + j * s.m] : (j == t - s.m ? 1. : 0.)) * d.weight[t];
}

__global__ void dual_defect(State s, Repair d) {
    __shared__ double part[N];
    int j = blockIdx.x, t = threadIdx.x;
    double a = 0., b = 0.;
    for (int i = t; i < s.m; i += N) {
        double v = s.B[i + s.m * j], u = d.y[s.rows[i].eq];
        double p = __dmul_rn(v, u), q = __dadd_rn(a, p), k = __dsub_rn(q, a);
        b += fma(v, u, -p) + ((a - (q - k)) + (p - k));
        a = q;
    }
    part[t] = a + b;
    __syncthreads();
    for (int l = N / 2; l; l /= 2) {
        if (t < l) part[t] += part[t + l];
        __syncthreads();
    }
    if (!t) d.step[j] = s.cols[j].g * s.stats->scale - d.z[s.cols[j].slot] - part[0];
}

__global__ void apply_repair(State s, Repair d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.m) {
        const Row &r = s.rows[i];
        double y = d.y[r.eq] + d.step[i] * d.weight[i];
        if (!isfinite(y)) {
            atomicExch(&s.stats->fail, 28);
            return;
        }
        // The two epigraph prices must sum to q and have difference y.
        y = fmin(r.price, fmax(-r.price, y));
        d.y[r.eq] = y;
        d.y[r.plus] = .5 * (r.price - y);
        d.y[r.minus] = .5 * (r.price + y);
    }
    if (i < s.k) {
        const Col &c = s.cols[i];
        double z = d.z[c.slot] + d.step[s.m + i] * d.weight[s.m + i];
        if (!isfinite(z)) {
            atomicExch(&s.stats->fail, 29);
            return;
        }
        d.z[c.slot] = z;
    }
}

inline bool project_dual(State s, Repair d, cusolverDnHandle_t factor, cublasHandle_t blas, int *info,
                         double *work, int scratch, double *scratch2, int lwork) {
    const int m = s.m, k = s.k, ld = m + k;
    measure_slacks<<<blocks(m), N>>>(s, d);
    dual_jacobian<<<blocks(ld * k), N>>>(s, d);
    checked(cudaGetLastError());
    checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDgeqrf(factor, ld, k, s.WB, ld, s.tau, work, scratch, info); }));
    int e = -1;
    checked(cudaMemcpy(&e, info, sizeof(e), cudaMemcpyDeviceToHost));
    if (e) return false;
    for (int pass = 0; pass < 3; ++pass) {
        checked(cudaMemset(d.step, 0, ld * sizeof(double)));
        dual_defect<<<k, N>>>(s, d);
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, k, s.WB, ld,
                            d.step, 1); }));
        checked(cusolverDnDormqr(factor, CUBLAS_SIDE_LEFT, CUBLAS_OP_N, ld, 1, k, s.WB, ld, s.tau, d.step,
                                 ld, scratch2, lwork, info));
        checked(cudaMemcpy(&e, info, sizeof(e), cudaMemcpyDeviceToHost));
        if (e) return false;
        apply_repair<<<blocks(m), N>>>(s, d);
        checked(cudaGetLastError());
    }
    return true;
}
} // namespace ihpr_lad
