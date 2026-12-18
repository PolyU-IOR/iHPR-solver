#pragma once
#include "guarded_newton.cuh"
#include "../../state/preprocessing/preprocess.h"

namespace ihpr_newton {
struct RmsPair {
    double rhs, cost;
};

struct ScaleMap {
    double *r, *c;
    RmsPair *f;
};

template <class T> void replicate(T *&p, const T *a, size_t n) {
    checked(cudaMalloc(&p, n * sizeof(T)));
    checked(cudaMemcpyAsync(p, a, n * sizeof(T), cudaMemcpyDeviceToDevice));
}

template <bool tiled = false>
__global__ void get_divisor(sparseMatrix a, double *part, double *total, int pass) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= a.row || (tiled && a.rowPtr[i + 1] - a.rowPtr[i] > 1024)) return;
    int lane = threadIdx.x & 31;
    double v = 0.;
    for (int p = a.rowPtr[i] + lane; p < a.rowPtr[i + 1]; p += 32) {
        double x = fabs(a.value[p]);
        v = pass == 4 ? v + x : fmax(v, x);
    }
    for (int d = 16; d; d /= 2) {
        double x = __shfl_down_sync(0xffffffff, v, d);
        v = pass == 4 ? v + x : fmax(v, x);
    }
    if (!lane) {
        double q = sqrt(v);
        part[i] = q > 1.e-9 ? q : 1.;
        total[i] = pass ? total[i] * part[i] : part[i];
    }
}

template <bool tiled = false> __global__ void pair_divide(sparseMatrix a, double *r, double *c) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= a.row || (tiled && a.rowPtr[i + 1] - a.rowPtr[i] > 1024)) return;
    for (int p = a.rowPtr[i] + (threadIdx.x & 31); p < a.rowPtr[i + 1]; p += 32)
        a.value[p] /= r[i] * c[a.colIndex[p]];
}

__global__ void scale_sizes(Box b, ScaleMap s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double u = 0., v = 0.;
    if (i < b.n) u = b.c[i] / s.c[i];
    if (i < b.m)
        v = fmax(isfinite(b.b[i]) ? fabs(b.b[i]) : 0., isfinite(b.h[i]) ? fabs(b.h[i]) : 0.) / s.r[i];
    accumulate(u * u, &s.f->cost);
    accumulate(v * v, &s.f->rhs);
}

__global__ void normalize_sizes(int m, int n, RmsPair *f) {
    f->cost = f->cost == 0. ? 1. : fmax(1.e-12, sqrt(f->cost / n));
    f->rhs = f->rhs == 0. ? 1. : fmax(1.e-12, sqrt(f->rhs / m));
}

__global__ void apply_sizes(int m, int n, double *b, double *h, double *l, double *u, double *c,
                            ScaleMap s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < m) {
        b[j] = b[j] / s.r[j] / s.f->rhs;
        h[j] = h[j] / s.r[j] / s.f->rhs;
    }
    if (j < n) {
        l[j] = l[j] * s.c[j] / s.f->rhs;
        u[j] = u[j] * s.c[j] / s.f->rhs;
        c[j] = c[j] / s.c[j] / s.f->cost;
    }
}

__global__ void undo_scale(Box b, ScaleMap s, double *x, double *y, double *z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.m) y[i] = s.f->cost * (y[i] / s.r[i]);
    if (i < b.n) {
        double a = s.f->rhs * (x[i] / s.c[i]);
        x[i] = isfinite(a) ? fmin(b.u[i], fmax(b.l[i], a)) : a;
        z[i] = s.f->cost * (z[i] * s.c[i]);
    }
}

// Retain the original for independent device KKT and exact fallback.
// Distinguish the few long border rows from the ordinary warp rows.
__global__ void heavy_rows(sparseMatrix a, int *list) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.row && a.rowPtr[i + 1] - a.rowPtr[i] > 1024) list[1 + atomicAdd(list, 1)] = i;
}

template <bool divide>
__global__ void heavy_apply(sparseMatrix a, int *list, double *r, double *total, double *c, int pass) {
    __shared__ double sums[16];
    int t = threadIdx.x;
    for (int j = blockIdx.x; j < list[0]; j += gridDim.x) {
        int i = list[j + 1];
        double v = 0.;
        for (int k = a.rowPtr[i] + t; k < a.rowPtr[i + 1]; k += 512) {
            if constexpr (divide)
                a.value[k] /= r[i] * c[a.colIndex[k]];
            else {
                double x = fabs(a.value[k]);
                v = pass == 4 ? v + x : fmax(v, x);
            }
        }
        if constexpr (!divide) {
            for (int d = 16; d; d /= 2) {
                double x = __shfl_down_sync(0xffffffffu, v, d);
                v = pass == 4 ? v + x : fmax(v, x);
            }
            if (!(t & 31)) sums[t / 32] = v;
            __syncthreads();
            if (t < 32) {
                v = t < 16 ? sums[t] : 0.;
                for (int d = 16; d; d /= 2) {
                    double x = __shfl_down_sync(0xffffffffu, v, d);
                    v = pass == 4 ? v + x : fmax(v, x);
                }
                if (!t) {
                    double q = sqrt(v);
                    r[i] = q > 1.e-9 ? q : 1.;
                    total[i] = pass ? total[i] * r[i] : r[i];
                }
            }
            __syncthreads();
        }
    }
}

struct WorkingCopy {
    LP_info_gpu d{};
    Buffer<double> cols, rows;
    Buffer<RmsPair> sizes;
    Box orig{};
    ScaleMap map{};
    WorkingCopy() = default;
    WorkingCopy(const WorkingCopy &) = delete;

    ~WorkingCopy() { free_lp_info_on_error(&d); }

    bool copy(const LP_info_gpu &raw) {
        int m = raw.m, n = raw.n;
        if (!raw.A || raw.A->rowPtr64 || raw.A->colIndex64 || raw.A->numElements <= 0 ||
            raw.A->numElements > 40000000 || m <= 0 || n <= 0 || m > 5000000 || n > 6000000)
            return false;
        orig = {raw.l, raw.u, raw.AL, raw.AU, raw.c, n, m};
        d.m = m;
        d.n = n;
        d.obj_constant = raw.obj_constant;
        d.A = new sparseMatrix{};
        auto a = d.A;
        a->row = m;
        a->col = n;
        a->numElements = raw.A->numElements;
        replicate(a->rowPtr, raw.A->rowPtr, size_t(m) + 1);
        replicate(a->colIndex, raw.A->colIndex, a->numElements);
        replicate(a->value, raw.A->value, a->numElements);
        replicate(d.AL, raw.AL, m);
        replicate(d.AU, raw.AU, m);
        replicate(d.l, raw.l, n);
        replicate(d.u, raw.u, n);
        replicate(d.c, raw.c, n);
        auto skip = [](LP_info_gpu *) { return false; };
        hprlp::row_sparsify::prepare_resident_model_with_builders(&d, skip, skip);
        if (!d.AT || !d.AT->rowPtr || !d.AT->colIndex) return false;
        return true;
    }

    template <bool tiled = false> bool scale(const LP_info_gpu &raw) {
        if (!copy(raw)) return false;
        int m = d.m, n = d.n;
        rows.allocate(m);
        cols.allocate(n);
        sizes.allocate(1);
        map = {rows.p, cols.p, sizes.p};
        Buffer<double> r(m), c(n);
        Buffer<int> rw, cw;
        if constexpr (tiled) {
            rw.allocate(m + 1);
            cw.allocate(n + 1);
            rw.zero_async(1);
            cw.zero_async(1);
            heavy_rows<<<blocks(m), nt>>>(*d.A, rw.p);
            heavy_rows<<<blocks(n), nt>>>(*d.AT, cw.p);
        }
        for (int t = 0; t < 5; t++) {
            get_divisor<tiled><<<blocks(32 * m), nt>>>(*d.A, r.p, rows.p, t);
            get_divisor<tiled><<<blocks(32 * n), nt>>>(*d.AT, c.p, cols.p, t);
            if constexpr (tiled) {
                heavy_apply<false><<<128, 512>>>(*d.A, rw.p, r.p, rows.p, nullptr, t);
                heavy_apply<false><<<128, 512>>>(*d.AT, cw.p, c.p, cols.p, nullptr, t);
                heavy_apply<true><<<128, 512>>>(*d.A, rw.p, r.p, nullptr, c.p, t);
                heavy_apply<true><<<128, 512>>>(*d.AT, cw.p, c.p, nullptr, r.p, t);
            }
            pair_divide<tiled><<<blocks(32 * m), nt>>>(*d.A, r.p, c.p);
            pair_divide<tiled><<<blocks(32 * n), nt>>>(*d.AT, c.p, r.p);
            checked(cudaGetLastError());
        }
        checked(cudaMemsetAsync(sizes.p, 0, sizeof(RmsPair)));
        scale_sizes<<<blocks(std::max(m, n)), nt>>>(orig, map);
        normalize_sizes<<<1, 1>>>(m, n, sizes.p);
        apply_sizes<<<blocks(std::max(m, n)), nt>>>(m, n, d.AL, d.AU, d.l, d.u, d.c, map);
        checked(cudaGetLastError());
        return true;
    }

    void restore(double *x, double *y, double *z) {
        undo_scale<<<blocks(std::max(d.m, d.n)), nt>>>(orig, map, x, y, z);
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_newton
