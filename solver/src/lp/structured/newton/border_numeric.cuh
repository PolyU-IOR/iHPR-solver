#pragma once
#include "border_layout.cuh"

namespace ihpr_newton::border {
struct State {
    double **a, **b, **f;
    double *u, *p, *v, *z;
    int *status, *bad;
};

__global__ void addresses(Shape h, Tiles o, State a) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < h.t) {
        a.a[j] = o.d + j * h.h * h.h;
        a.b[j] = a.u + j * h.r * h.q;
        a.f[j] = a.v + j * h.r;
    }
}

__global__ void scaled(Shape h, Layout l, Tiles o, const double *w) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < h.nlocal * h.h) o.w[j] = o.m[j] * w[l.cols[j / h.h]];
}

__global__ void shifted(Shape h, Layout l, Tiles o, const double *w, State a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h.t * h.r * h.q) return;
    int row = i % h.r, k = i / h.r, b = k / h.q, col = k % h.q;
    int offset = (b * h.h + row) * h.h;
    if (!col) {
        int original = l.rows[b * h.r + row];
        o.d[offset + row] += original < 0 ? 1. : w[h.n + original];
    }
    a.u[i] =
        col < h.s ? o.d[(b * h.h + h.r + col) * h.h + row] : o.local[(b * h.c + col - h.s) * h.r + row];
}

// Store the negative of the link-link block so the second Cholesky is SPD.
__global__ void initialize_border(Shape h, Layout l, Tiles o, const double *w, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h.k * h.k) return;
    int r = i % h.k, c = i / h.k;
    double v = 0.;
    if (r == c) {
        if (r < h.e)
            v = w[h.n + l.rows[h.t * h.r + r]];
        else {
            double d = w[l.cols[h.nlocal + r - h.e]];
            if (!(d > 0.) || !isfinite(1. / d))
                atomicExch(bad, 1);
            else
                v = 1. / d;
        }
    }
    if (r < h.e && c >= h.e) v = o.direct[r + h.e * (c - h.e)];
    o.global[i] = v;
}

__global__ void assemble(Shape h, Layout l, Tiles o, State a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h.t * h.q * h.q) return;
    int r = i % h.q, j = i / h.q, b = j / h.q, c = j % h.q;
    int ir = l.reverse[b * h.q + r], ic = l.reverse[b * h.q + c];
    if (ir < 0 || ic < 0) return;
    double v = -a.p[i];
    if (r < h.s && c < h.s) v += o.d[(b * h.h + h.r + c) * h.h + h.r + r];
    if (ir >= h.e && ic >= h.e) v = -v;
    atomicAdd(o.global + ir + h.k * ic, v);
}

__global__ void failures(int n, State a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a.status[i]) atomicExch(a.bad, 2);
}

__global__ void project_rhs(Shape h, Layout l, State a, const double *rhs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h.t * h.r) {
        int j = l.rows[i];
        a.v[i] = j < 0 ? 0. : rhs[j];
    }
    if (i < h.k) a.z[i] = i < h.e ? rhs[l.rows[h.t * h.r + i]] : 0.;
}

__global__ void lower_rhs(Shape h, Layout l, State a) {
    int lane = threadIdx.x & 31;
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= h.t * h.q) return;
    int col = l.reverse[i];
    if (col < 0) return;
    double sum = 0.;
    for (int k = lane; k < h.r; k += 32)
        sum = fma(a.u[i * h.r + k], a.v[(i / h.q) * h.r + k], sum);
    for (int d = 16; d; d /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!lane) atomicAdd(a.z + col, -sum);
}

__global__ void upper_rhs(Shape h, Layout l, State a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h.t * h.r) return;
    int b = i / h.r, r = i % h.r;
    double v = a.v[i];
    for (int j = b * h.q; j < (b + 1) * h.q; ++j) {
        int col = l.reverse[j];
        if (col >= 0) v = fma(-a.u[j * h.r + r], a.z[col], v);
    }
    a.v[i] = v;
}

__global__ void distribute(Shape h, Layout l, State a, double *x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h.t * h.r + h.e && l.rows[i] >= 0) x[l.rows[i]] = i < h.t * h.r ? a.v[i] : a.z[i - h.t * h.r];
}

struct Factor {
    Pattern *p = nullptr;
    Shape h{};
    State a{};
    Buffer<int> status, bad;
    Buffer<double *> array;
    Buffer<double> u, products, scratch, v, z;
    double *x = nullptr, *rhs = nullptr;
    int bytes = 0;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t chol = nullptr;

    ~Factor() {
        if (chol) cusolverDnDestroy(chol);
        if (blas) cublasDestroy(blas);
    }

    void setup(Pattern &pat, double *solution, double *right, bool) {
        p = &pat;
        h = p->h;
        x = solution;
        rhs = right;
        checked(cublasCreate(&blas));
        checked(cusolverDnCreate(&chol));
        array.allocate(3 * h.t);
        status.allocate(h.t + 2);
        bad.allocate(1);
        u.allocate(h.t * h.r * h.q);
        products.allocate(h.t * h.q * h.q);
        v.allocate(h.t * h.r);
        z.allocate(h.k);
        a = {array.p, array.p + h.t, array.p + 2 * h.t, u.p, products.p, v.p, z.p, status.p, bad.p};
        addresses<<<blocks(h.t), nt>>>(h, p->o, a);
        checked(cudaGetLastError());
        int k = 0;
        const auto lo = CUBLAS_FILL_MODE_LOWER;
        checked(cusolverDnDpotrf_bufferSize(chol, lo, h.e, p->o.global, h.k, &bytes));
        checked(cusolverDnDpotrf_bufferSize(chol, lo, h.g, p->o.global + h.e * (h.k + 1), h.k, &k));
        bytes = std::max(1, std::max(bytes, k));
        scratch.allocate(bytes);
    }

    bool analyze() { return true; }

    void triangle(double **target, int n, cublasOperation_t flow) {
        double one = 1.;
        checked(ihpr_time::measure(ihpr_time::Linear,[&]{return cublasDtrsmBatched(blas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, flow,
                                   CUBLAS_DIAG_NON_UNIT, h.r, n, &one, a.a, h.h, target, h.r, h.t);},1LL*n*h.t));
    }

    void factor(bool) {
        const auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
        const auto lo = CUBLAS_FILL_MODE_LOWER;
        double one = 1., zero = 0.;
        auto o = p->o;
        bad.zero_async(1);
        scaled<<<blocks(h.h * h.nlocal), nt>>>(h, p->p, o, p->weight);
        checked(cudaGetLastError());
        checked(cublasDgemmStridedBatched(blas, N, T, h.h, h.h, h.w, &one, o.w, h.h, h.h * h.w, o.m, h.h,
                                          h.h * h.w, &zero, o.d, h.h, h.h * h.h, h.t));
        shifted<<<blocks(h.t * h.r * h.q), nt>>>(h, p->p, o, p->weight, a);
        initialize_border<<<blocks(h.k * h.k), nt>>>(h, p->p, o, p->weight, bad.p);
        checked(cudaGetLastError());
        checked(cusolverDnDpotrfBatched(chol, lo, h.r, a.a, h.h, a.status, h.t));
        triangle(a.b, h.q, N);
        checked(cublasDgemmStridedBatched(blas, T, N, h.q, h.q, h.r, &one, a.u, h.r, h.r * h.q, a.u, h.r,
                                          h.r * h.q, &zero, a.p, h.q, h.q * h.q, h.t));
        assemble<<<blocks(h.t * h.q * h.q), nt>>>(h, p->p, o, a);
        checked(cudaGetLastError());
        double *B = o.global, *J = B + h.e * h.k, *P = J + h.e;
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(chol, lo, h.e, B, h.k, scratch.p, bytes, status.p + h.t); }));
        checked(ihpr_time::measure(ihpr_time::Linear,[&]{return cublasDtrsm(blas, CUBLAS_SIDE_LEFT, lo, N, CUBLAS_DIAG_NON_UNIT, h.e, h.g, &one, B, h.k, J,
                            h.k);},h.g));
        checked(cublasDsyrk(blas, lo, T, h.g, h.e, &one, J, h.k, &one, P, h.k));
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(chol, lo, h.g, P, h.k, scratch.p, bytes, status.p + h.t + 1); }));
        failures<<<blocks(h.t + 2), nt>>>(h.t + 2, a);
        checked(cudaGetLastError());
    }

    int info() { return bad.get(); }

    void solve() {
        const auto N = CUBLAS_OP_N, T = CUBLAS_OP_T;
        const auto lo = CUBLAS_FILL_MODE_LOWER;
        const auto diag = CUBLAS_DIAG_NON_UNIT;
        auto B = p->o.global, J = B + h.e * h.k, P = J + h.e;
        double *f = a.z, *g = f + h.e;
        double one = 1., neg = -1.;
        project_rhs<<<blocks(std::max(h.k, h.t * h.r)), nt>>>(h, p->p, a, rhs);
        checked(cudaGetLastError());
        triangle(a.f, 1, N);
        lower_rhs<<<blocks(32 * h.t * h.q), nt>>>(h, p->p, a);
        checked(cudaGetLastError());
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, lo, N, diag, h.e, B, h.k, f, 1); }));
        checked(cublasDgemv(blas, T, h.e, h.g, &one, J, h.k, f, 1, &neg, g, 1));
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, lo, N, diag, h.g, P, h.k, g, 1); }));
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, lo, T, diag, h.g, P, h.k, g, 1); }));
        checked(cublasDgemv(blas, N, h.e, h.g, &neg, J, h.k, g, 1, &one, f, 1));
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(blas, lo, T, diag, h.e, B, h.k, f, 1); }));
        upper_rhs<<<blocks(h.t * h.r), nt>>>(h, p->p, a);
        checked(cudaGetLastError());
        triangle(a.f, 1, T);
        distribute<<<blocks(h.t * h.r + h.e), nt>>>(h, p->p, a, x);
        checked(cudaGetLastError());
    }
};

using Solver = GuardedModel<BoundedModel<Pattern, Factor>>;
} // namespace ihpr_newton::border
