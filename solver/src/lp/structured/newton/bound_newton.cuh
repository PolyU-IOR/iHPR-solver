// Infeasible-start Newton steps for a bounded LP. Activity variables share the box metric.
// Only the independent full-model validation can certify a recovered point.
#pragma once
#include "dense_normal.cuh"
#include "../../presolve/row_sparsify_device.h"
#include <cusparse.h>

namespace ihpr_newton {
inline void sparse_status(cusparseStatus_t s) {
    if (s != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error("Newton product status " + std::to_string(int(s)));
}

struct Multiply {
    cusparseHandle_t handle = nullptr;
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnVecDescr_t x = nullptr, y = nullptr;
    Buffer<unsigned char> temp;

    ~Multiply() {
        if (x) cusparseDestroyDnVec(x);
        if (y) cusparseDestroyDnVec(y);
        if (matrix) cusparseDestroySpMat(matrix);
        if (handle) cusparseDestroy(handle);
    }

    void setup(sparseMatrix a, double *input, double *out) {
        sparse_status(cusparseCreate(&handle));
        sparse_status(cusparseCreateCsr(&matrix, a.row, a.col, a.numElements, a.rowPtr, a.colIndex, a.value,
                                        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                                        CUDA_R_64F));
        sparse_status(cusparseCreateDnVec(&x, a.col, input, CUDA_R_64F));
        sparse_status(cusparseCreateDnVec(&y, a.row, out, CUDA_R_64F));
        double one = 1., zero = 0.;
        size_t bytes = 0;
        sparse_status(cusparseSpMV_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, x,
                                              &zero, y, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, &bytes));
        temp.allocate(std::max<size_t>(1, bytes));
    }

    void run(double *input, double *out) {
        double one = 1., zero = 0.;
        sparse_status(cusparseDnVecSetValues(x, input));
        sparse_status(cusparseDnVecSetValues(y, out));
        sparse_status(cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, x, &zero, y,
                                   CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, temp.p));
    }
};

struct Box {
    const double *l, *u, *b, *h, *c;
    int n, m;

    __device__ double lower(int j) const { return j < n ? l[j] : b[j - n]; }

    __device__ double upper(int j) const { return j < n ? u[j] : h[j - n]; }

    __device__ double cost(int j) const { return j < n ? c[j] : 0.; }
};

struct Point {
    double *v, *s, *t, *p, *r;
};

struct Work {
    Point a, step;
    double *weight, *scaled, *trial, *aty, *atdy, *y, *dy, *rhs;
};

struct Stats {
    double primal, dual, centering, mu, affine, count;
    int bad;
};

__device__ inline void invalid(Stats *s, int bit) {
    atomicOr(&s->bad, bit);
}

__device__ inline void accumulate(double val, double *sum) {
    for (int d = 16; d; d /= 2)
        val += __shfl_down_sync(0xffffffff, val, d);
    if (!(threadIdx.x & 31)) atomicAdd(sum, val);
}

__device__ inline void posmax(double val, double *out) {
    for (int d = 16; d; d /= 2)
        val = fmax(val, __shfl_down_sync(0xffffffff, val, d));
    if (!(threadIdx.x & 31))
        atomicMax(reinterpret_cast<unsigned long long *>(out),
                  static_cast<unsigned long long>(__double_as_longlong(val)));
}

__global__ void initialize(Box b, Work w, Stats *st) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < b.m) w.y[j] = 0.;
    if (j >= b.m + b.n) return;
    double l = b.lower(j), u = b.upper(j);
    bool L = isfinite(l) && l < u, U = isfinite(u) && l < u;
    if (!(l <= u) || (l == u && !isfinite(l)) || !isfinite(b.cost(j))) invalid(st, 1);
    double v =
        l == u ? l : (L && U ? .5 * l + .5 * u : (L ? fmax(0., l + 1.) : (U ? fmin(0., u - 1.) : 0.)));
    w.a.v[j] = v;
    w.a.s[j] = L ? fmax(.1, v - l) : 1.;
    w.a.t[j] = U ? fmax(.1, u - v) : 1.;
    w.a.p[j] = L ? 1. : 0.;
    w.a.r[j] = U ? 1. : 0.;
}

template <bool correct> __global__ void stationarity(Box b, Work w, Stats *st, double rho, double delta) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b.m + b.n) return;
    double l = b.lower(j), u = b.upper(j);
    double p = w.a.p[j], r = w.a.r[j], s = w.a.s[j], t = w.a.t[j], v = w.a.v[j];
    double left = isfinite(l) && l < u ? v - l - s : 0.;
    double right = isfinite(u) && l < u ? u - v - t : 0.;
    double g = (j < b.n ? w.aty[j] : -w.y[j - b.n]) - b.cost(j);
    double ql = 0., qu = 0.;
    if (correct) {
        if (p > 0.) ql = st->centering - w.step.s[j] * w.step.p[j];
        if (r > 0.) qu = st->centering - w.step.t[j] * w.step.r[j];
    }
    g += (ql - p * left) / s - (qu - r * right) / t;
    double W = l == u ? 0. : 1. / (p / s + r / t + rho);
    if (!correct) w.weight[j] = W + (j < b.n ? 0. : delta);
    w.scaled[j] = W * g;
    w.trial[j] = v + W * g;
    if (!isfinite(W) || !isfinite(w.trial[j])) invalid(st, 2);
}

__global__ void form_rhs(Box b, Work w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.m) w.rhs[i] = w.trial[b.n + i] - w.rhs[i];
}

template <bool correct> __global__ void direction(Box b, Work w, Stats *st, double rho) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double ap = 0., ad = 0.;
    if (j < b.m + b.n) {
        double l = b.lower(j), u = b.upper(j);
        bool L = isfinite(l) && l < u, U = isfinite(u) && l < u;
        double v = w.a.v[j], s = w.a.s[j], t = w.a.t[j], p = w.a.p[j], r = w.a.r[j];
        double W = l == u ? 0. : 1. / (p / s + r / t + rho);
        double dv = fma(W, j < b.n ? w.atdy[j] : -w.dy[j - b.n], w.scaled[j]);
        double ds = L ? dv + (v - l - s) : 0., dt = U ? -dv + (u - v - t) : 0.;
        double ql = 0., qu = 0.;
        if (correct) {
            if (L) ql = st->centering - w.step.s[j] * w.step.p[j];
            if (U) qu = st->centering - w.step.t[j] * w.step.r[j];
        }
        double dp = L ? (ql - p * ds) / s - p : 0., dr = U ? (qu - r * dt) / t - r : 0.;
        if (!isfinite(dv) || !isfinite(ds) || !isfinite(dt) || !isfinite(dp) || !isfinite(dr))
            invalid(st, 4);
        w.step.v[j] = dv;
        w.step.s[j] = ds;
        w.step.t[j] = dt;
        w.step.p[j] = dp;
        w.step.r[j] = dr;
        ap = fmax(0., fmax(-ds / s, -dt / t));
        ad = fmax(0., fmax(L ? -dp / p : 0., U ? -dr / r : 0.));
    }
    posmax(ap, &st->primal);
    posmax(ad, &st->dual);
}

__global__ void predict_gap(Box b, Work w, Stats *st) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double mu = 0., affine = 0., count = 0.;
    if (j < b.n + b.m) {
        double ap = 1. / fmax(1., st->primal), ad = 1. / fmax(1., st->dual);
        double s = w.a.s[j], t = w.a.t[j], p = w.a.p[j], r = w.a.r[j];
        mu = s * p + t * r;
        affine = fma(ap, w.step.s[j], s) * fma(ad, w.step.p[j], p) +
                 fma(ap, w.step.t[j], t) * fma(ad, w.step.r[j], r);
        count = (p > 0.) + (r > 0.);
    }
    accumulate(mu, &st->mu);
    accumulate(affine, &st->affine);
    accumulate(count, &st->count);
}

__global__ void center(Stats *st) {
    double ratio = fmax(0., fmin(1., st->affine / st->mu));
    st->centering = ratio * ratio * ratio * st->mu / fmax(1., st->count);
    if (!isfinite(st->mu) || !(st->mu > 0.) || !isfinite(st->affine)) invalid(st, 8);
    st->primal = st->dual = 0.;
}

__global__ void advance(Box b, Work w, Stats *st) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b.n + b.m) return;
    double ap = 1. / fmax(1., st->primal / .995), ad = 1. / fmax(1., st->dual / .995);
    if (j < b.m) w.y[j] = fma(ad, w.dy[j], w.y[j]);
    double v = fma(ap, w.step.v[j], w.a.v[j]);
    double s = fma(ap, w.step.s[j], w.a.s[j]), t = fma(ap, w.step.t[j], w.a.t[j]);
    double p = fma(ad, w.step.p[j], w.a.p[j]), r = fma(ad, w.step.r[j], w.a.r[j]);
    if (!(s > 0.) || !(t > 0.) || (w.a.p[j] > 0. && !(p > 0.)) || (w.a.r[j] > 0. && !(r > 0.)) ||
        !isfinite(v) || !isfinite(s + t + p + r))
        invalid(st, 16);
    w.a.v[j] = v;
    w.a.s[j] = s;
    w.a.t[j] = t;
    w.a.p[j] = p;
    w.a.r[j] = r;
}

__global__ void row_cone(Box b, const double *y, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.m) return;
    double t = y[i];
    if (!isfinite(b.b[i])) t = fmin(t, 0.);
    if (!isfinite(b.h[i])) t = fmax(t, 0.);
    out[i] = t;
}

__global__ void col_cone(Box b, Work w, double *x, double *z) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b.n) return;
    x[j] = fmin(b.u[j], fmax(w.a.v[j], b.l[j]));
    z[j] = b.l[j] == b.u[j] ? b.c[j] - w.atdy[j] : w.a.p[j] - w.a.r[j];
}

template <class Matrix, class Numeric> struct BoundedModel {
    Buffer<double> memory;
    Buffer<Stats> stats;
    Work w{};
    Box b{};
    Multiply A, AT;
    Matrix pat;
    Numeric fac;
    double rho = 1.e-7, delta = 1.e-7;
    int size = 0;

    void allocate(const LP_info_gpu &a) {
        int n = a.n, m = a.m;
        size = n + m;
        b = {a.l, a.u, a.AL, a.AU, a.c, n, m};
        memory.allocate(size_t(13) * size + 2 * n + 3 * m);
        double *p = memory.p;
        auto part = [&](int k) {
            double *r = p;
            p += k;
            return r;
        };
        auto point = [&]() { return Point{part(size), part(size), part(size), part(size), part(size)}; };
        w = Work{point(), point(), part(size), part(size), part(size),
                 part(n), part(n), part(m),    part(m),    part(m)};
        stats.allocate(1);
        checked(cudaMemset(stats.p, 0, sizeof(Stats)));
        initialize<<<blocks(size), nt>>>(b, w, stats.p);
        checked(cudaGetLastError());
        A.setup(*a.A, w.trial, w.rhs);
        AT.setup(*a.AT, w.y, w.aty);
    }

    void metric() {
        AT.run(w.y, w.aty);
        stationarity<false><<<blocks(size), nt>>>(b, w, stats.p, rho, delta);
        checked(cudaGetLastError());
        pat.update(w.weight);
    }

    bool prepare(const LP_info_gpu &a, bool use_amd = false) {
        if (!pat.build(a)) return false;
        allocate(a);
        metric();
        if (stats.get().bad) return false;
        fac.setup(pat, w.dy, w.rhs, use_amd);
        return fac.analyze();
    }

    template <bool correct> void solve() {
        if (correct) {
            stationarity<true><<<blocks(size), nt>>>(b, w, stats.p, rho, delta);
            checked(cudaGetLastError());
        }
        A.run(w.trial, w.rhs);
        form_rhs<<<blocks(b.m), nt>>>(b, w);
        checked(cudaGetLastError());
        fac.solve();
        AT.run(w.dy, w.atdy);
        direction<correct><<<blocks(size), nt>>>(b, w, stats.p, rho);
        checked(cudaGetLastError());
    }

    int step(bool first) {
        if (!first) {
            checked(cudaMemset(stats.p, 0, sizeof(Stats)));
            metric();
        }
        fac.factor(first);
        int flag = fac.info();
        if (flag) return flag;
        solve<false>();
        predict_gap<<<blocks(size), nt>>>(b, w, stats.p);
        center<<<1, 1>>>(stats.p);
        checked(cudaGetLastError());
        solve<true>();
        advance<<<blocks(size), nt>>>(b, w, stats.p);
        checked(cudaGetLastError());
        return -stats.get().bad;
    }

    void point(double *x, double *y, double *z) {
        row_cone<<<blocks(b.m), nt>>>(b, w.y, y);
        checked(cudaGetLastError());
        AT.run(y, w.atdy);
        col_cone<<<blocks(b.n), nt>>>(b, w, x, z);
        checked(cudaGetLastError());
    }
};

using Bounded = BoundedModel<Pattern, Factor>;
} // namespace ihpr_newton
