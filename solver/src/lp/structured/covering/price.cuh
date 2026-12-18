#pragma once
#include "../newton/dense_normal.cuh"
#include <climits>

namespace ihpr_cover {
using ihpr_device::checked;
using ihpr_device::Buffer;
using ihpr_device::blocks;
constexpr int nt = 256;

struct Input {
    int n, m, nnz;
    const int *row, *index;
    const double *value, *cost, *lo, *hi, *lower, *upper;
    int *ptr, *rows;
};

struct Report {
    int bad, active, missing, longest;
    double seed, raw, dual, primal, peak, violation;
};

struct Entropy {
    double *p0, *p, *start, *prev, *v, *w, *x, *slack, *ratio;
    int *eligible;
    Report *info;
};

__device__ inline double sum_row(double v) {
    __shared__ double a[nt];
    int k = threadIdx.x;
    a[k] = v;
    __syncthreads();
    for (int z = nt / 2; z; z >>= 1) {
        if (k < z) a[k] += a[k + z];
        __syncthreads();
    }
    return a[0];
}

__device__ inline double min_row(double v) {
    __shared__ double a[nt];
    int k = threadIdx.x;
    a[k] = v;
    __syncthreads();
    for (int z = nt / 2; z; z >>= 1) {
        if (k < z) a[k] = fmin(a[k], a[k + z]);
        __syncthreads();
    }
    return a[0];
}

template <bool Build> __global__ void index_rows(Input a, Report *h, int *cursor) {
    int i = blockIdx.x;
    int begin = a.row[i], end = a.row[i + 1];
    if (begin < 0 || begin >= end || end > a.nnz || a.lower[i] != 1. || a.upper[i] != INFINITY) {
        if (!threadIdx.x) atomicMax(&h->bad, 1);
        return;
    }
    for (int k = begin + threadIdx.x; k < end; k += nt) {
        int j = a.index[k];
        if (j < 0 || j >= a.n || a.value[k] != 1.) {
            atomicMax(&h->bad, 2);
            continue;
        }
        if (!Build)
            atomicAdd(a.ptr + j, 1);
        else
            a.rows[a.ptr[j] + atomicAdd(cursor + j, 1)] = i;
    }
}

__global__ void sort_columns(Input a, Report *h) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= a.n) return;
    int b = a.ptr[j], e = a.ptr[j + 1];
    if (a.lo[j] != 0. || !(a.hi[j] >= 1.) || !isfinite(a.cost[j]) || !(a.cost[j] > 0.) || e <= b ||
        e - b > 64) {
        atomicMax(&h->bad, 3);
        return;
    }
    atomicMax(&h->longest, e - b);
    for (int k = b + 1; k < e; k++) {
        int q = a.rows[k], t = k;
        while (t > b && a.rows[t - 1] > q) {
            a.rows[t] = a.rows[t - 1];
            --t;
        }
        if (t > b && a.rows[t - 1] == q) atomicMax(&h->bad, 4);
        a.rows[t] = q;
    }
}

__global__ void seeds(Input a, Entropy x) {
    int i = blockIdx.x;
    double low = INFINITY;
    for (int k = a.row[i] + threadIdx.x; k < a.row[i + 1]; k += nt) {
        int j = a.index[k];
        low = fmin(low, a.cost[j] / (a.ptr[j + 1] - a.ptr[j]));
    }
    double d = min_row(low);
    if (!threadIdx.x) {
        x.p0[i] = x.p[i] = x.start[i] = x.prev[i] = d;
        if (!(d > 0.) || !isfinite(d)) atomicMax(&x.info->bad, 5);
    }
}

__device__ inline double bundle(Input a, int j, const double *p) {
    double s = 0.;
    for (int k = a.ptr[j]; k < a.ptr[j + 1]; k++)
        s += p[a.rows[k]];
    return s;
}

__global__ void weights(Input a, Entropy x) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < a.n) x.w[j] = bundle(a, j, x.p0);
}

__global__ void predict(Entropy x, int m, double f) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= m) return;
    double y = x.p[i], u = x.start[i];
    x.start[i] = x.prev[i] = y;
    x.p[i] = fmax(0., y + f * (y - u));
}

__global__ void extrapolate(Entropy x, int m, double mom) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= m) return;
    double p = x.p[i];
    x.v[i] = fmax(0., p + mom * (p - x.prev[i]));
    x.prev[i] = p;
}

template <bool Final> __global__ void pricing(Input a, Entropy x, double T, double band) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= a.n) return;
    double use = bundle(a, j, Final ? x.p : x.v);
    double slack = (a.cost[j] - use) / x.w[j];
    if (!isfinite(slack)) {
        atomicMax(&x.info->bad, 6);
        return;
    }
    double f = x.x[j] = exp(fmax(-330., fmin(80., -slack / T)));
    if (Final) {
        x.slack[j] = slack;
        x.ratio[j] = use / a.cost[j];
        int keep = x.eligible[j] = (slack < band);
        if (keep) atomicAdd(&x.info->active, 1);
        atomicMax(reinterpret_cast<unsigned long long *>(&x.info->peak),
                  (unsigned long long)__double_as_longlong(x.ratio[j]));
        atomicAdd(&x.info->primal, a.cost[j] * fmin(1., f));
    }
}

template <bool Final> __global__ void coverage(Input a, Entropy x, double T) {
    int i = blockIdx.x;
    double s = 0.;
    bool include = false;
    for (int k = a.row[i] + threadIdx.x; k < a.row[i + 1]; k += nt) {
        int j = a.index[k];
        s += x.x[j];
        if (Final) include = include || x.eligible[j];
    }
    double load = sum_row(s);
    int valid = Final ? __syncthreads_or(include) : 1;
    if (!threadIdx.x) {
        if (!isfinite(load) || !(load > 0.)) {
            atomicMax(&x.info->bad, 7);
            return;
        }
        if (!Final)
            x.p[i] = fmax(0., x.v[i] - T * x.p0[i] * log(load));
        else {
            if (!valid) atomicAdd(&x.info->missing, 1);
            atomicAdd(&x.info->seed, x.p0[i]);
            atomicAdd(&x.info->raw, x.p[i]);
            atomicAdd(&x.info->dual, x.p[i] / fmax(x.info->peak, 1.));
            atomicMax(reinterpret_cast<unsigned long long *>(&x.info->violation),
                      (unsigned long long)__double_as_longlong(fmax(0., 1. - load)));
        }
    }
}

struct Cold {
    Input a{};
    Entropy x{};
    Buffer<int> ptr, rows, eligible;
    Buffer<double> p0, p, start, prev, v, w, flow, slack, ratio;
    Buffer<Report> stats;
    Report h{};

    bool ready() {
        checked(cudaGetLastError());
        h = stats.get();
        return !h.bad;
    }

    bool init(const LP_info_gpu &lp) {
        if (!lp.A || lp.A->rowPtr64 || lp.A->colIndex64 || lp.obj_constant != 0. || lp.n <= 0 ||
            lp.n > 4000000 || lp.m <= 0 || lp.m > 12500 || lp.A->numElements <= 0 ||
            lp.A->numElements > 60000000)
            return false;
        int n = lp.n, m = lp.m, k = lp.A->numElements;
        ptr.allocate(n + 1);
        ptr.zero_async(n + 1);
        rows.allocate(k);
        stats.allocate(1);
        stats.zero_async(1);
        a = {n,    m,    k,     lp.A->rowPtr, lp.A->colIndex, lp.A->value, lp.c,
             lp.l, lp.u, lp.AL, lp.AU,        ptr.p,          rows.p};
        eligible.allocate(n);
        eligible.zero_async(n);
        index_rows<false><<<m, nt>>>(a, stats.p, nullptr);
        if (!ready()) return false;
        size_t bytes = 0;
        checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, ptr.p, ptr.p, n + 1));
        Buffer<unsigned char> temp(std::max(size_t(1), bytes));
        checked(cub::DeviceScan::ExclusiveSum(temp.p, bytes, ptr.p, ptr.p, n + 1));
        int nnz = 0;
        checked(cudaMemcpy(&nnz, ptr.p + n, sizeof(int), cudaMemcpyDeviceToHost));
        if (nnz != k) return false;
        index_rows<true><<<m, nt>>>(a, stats.p, eligible.p);
        sort_columns<<<blocks(n), nt>>>(a, stats.p);
        if (!ready()) return false;
        p0.allocate(m);
        p.allocate(m);
        prev.allocate(m);
        start.allocate(m);
        v.allocate(m);
        w.allocate(n);
        flow.allocate(n);
        slack.allocate(n);
        ratio.allocate(n);
        x = {p0.p, p.p, start.p, prev.p, v.p, w.p, flow.p, slack.p, ratio.p, eligible.p, stats.p};
        seeds<<<m, nt>>>(a, x);
        weights<<<blocks(n), nt>>>(a, x);
        return ready();
    }

    bool fit(double band) {
        double T = .125;
        for (int k = 0; k < 5; k++) {
            if (k) T *= .36;
            predict<<<blocks(a.m), nt>>>(x, a.m, k ? .36 : 0.);
            for (int j = 0; j < 24; j++) {
                extrapolate<<<blocks(a.m), nt>>>(x, a.m, std::min(.75, j / (j + 3.)));
                pricing<false><<<blocks(a.n), nt>>>(a, x, T, band);
                coverage<false><<<a.m, nt>>>(a, x, T);
            }
        }
        pricing<true><<<blocks(a.n), nt>>>(a, x, T, band);
        coverage<true><<<a.m, nt>>>(a, x, T);
        return ready() && !h.missing && h.active > 0 && h.dual > 0. && std::isfinite(h.primal);
    }
};
} // namespace ihpr_cover
