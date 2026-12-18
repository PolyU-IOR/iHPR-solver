#pragma once
#include "../newton/dense_normal.cuh"
#include <chrono>

// Equality LPs with three unit incidences per column. Row signs are
// normalized locally. Full, original-coordinate residuals decide acceptance.
namespace ihpr_triplet {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::checked;
constexpr int nt = 256;

struct Metric {
    int bad, count;
    double width, cost;
};

struct Incidence {
    int n, m, nz;
    const int *p, *j;
    const double *value, *l, *u, *c, *b, *top;
    int *sign;
    int4 *index;
    Metric *info;
};

struct Plane {
    int4 *item;
    double *x, *anchor, *l, *u, *cost;
    double *y, *old, *change, *base, *sum, *step;
};

__global__ void incidence(Incidence a) {
    int i = blockIdx.x;
    int l = a.p[i], r = a.p[i + 1];
    if (l < 0 || l >= r || r > a.nz || !isfinite(a.b[i]) || a.b[i] != a.top[i]) {
        if (!threadIdx.x) atomicExch(&a.info->bad, 1);
        return;
    }
    double s = a.value[l];
    if (!threadIdx.x) a.sign[i] = s < 0. ? -1 : 1;
    for (int k = l + threadIdx.x; k < r; k += nt) {
        int j = a.j[k];
        if (j < 0 || j >= a.n || a.value[k] != s || fabs(s) != 1.) {
            atomicExch(&a.info->bad, 2);
            continue;
        }
        int d = atomicAdd(&a.index[j].w, 1);
        if (!d)
            a.index[j].x = i;
        else if (d == 1)
            a.index[j].y = i;
        else if (d == 2)
            a.index[j].z = i;
        else
            atomicExch(&a.info->bad, 3);
    }
}

__global__ void seed(Incidence a, double *x) {
    int j = blockIdx.x * nt + threadIdx.x;
    double w = 0., v = 0.;
    if (j < a.n) {
        int4 d = a.index[j];
        double l = a.l[j], u = a.u[j], c = a.c[j];
        if (d.w != 3 || d.x == d.y || d.x == d.z || d.y == d.z || !(l <= u) || !isfinite(c) ||
            !isfinite(u - l))
            atomicExch(&a.info->bad, 4);
        x[j] = .5 * l + .5 * u;
        w = u - l;
        v = w * c;
        if (d.x > d.y) {
            int t = d.x;
            d.x = d.y;
            d.y = t;
        }
        if (d.y > d.z) {
            int t = d.y;
            d.y = d.z;
            d.z = t;
        }
        if (d.x > d.y) {
            int t = d.x;
            d.x = d.y;
            d.y = t;
        }
        d.w = j;
        a.index[j] = d;
    }
    for (int h = 16; h; h >>= 1) {
        w += __shfl_down_sync(0xffffffff, w, h);
        v += __shfl_down_sync(0xffffffff, v, h);
    }
    if (!(threadIdx.x & 31)) {
        atomicAdd(&a.info->width, w);
        atomicAdd(&a.info->cost, v);
    }
}

__global__ void init_rows(Incidence a, Plane p, double shift, bool first) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= a.m) return;
    if (first) {
        p.y[i] = shift;
        p.change[i] = 0.;
    }
    p.old[i] = p.y[i];
    p.base[i] = a.b[i] * a.sign[i];
    p.step[i] = 0.;
}

__device__ inline double dot3(int4 t, const double *v) {
    return v[t.x] + v[t.y] + v[t.z];
}

__device__ inline void add3(int4 t, double *v, double x) {
    atomicAdd(v + t.x, x);
    atomicAdd(v + t.y, x);
    atomicAdd(v + t.z, x);
}

__global__ void active(Incidence a, Plane p, const double *x, double zone) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= a.n) return;
    int4 d = a.index[j];
    double q = x[j], g = a.c[j] - dot3(d, p.y), l = a.l[j], u = a.u[j];
    double motion = fabs(p.change[d.x]) + fabs(p.change[d.y]) + fabs(p.change[d.z]);
    bool keep = l < u && ((q > l && q < u) || fabs(g) < zone + 1.5 * motion || (g > 0. ? q != l : q != u));
    if (keep) {
        unsigned mask = __activemask();
        int first = __ffs(mask) - 1, idx = 0, lane = threadIdx.x & 31;
        if (lane == first) idx = atomicAdd(&a.info->count, __popc(mask));
        idx = __shfl_sync(mask, idx, first) + __popc(mask & ((1u << lane) - 1u));
        p.item[idx] = d;
        p.x[idx] = p.anchor[idx] = q;
        p.l[idx] = l;
        p.u[idx] = u;
        p.cost[idx] = a.c[j];
        add3(d, p.step, 1.);
    } else if (q != 0.)
        add3(d, p.base, -q);
}

__global__ void diagonal(Plane p, int m, double t) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= m) return;
    p.step[i] = .995 / (3. * fmax(1., p.step[i]) * t);
    p.sum[i] = p.base[i];
}

__global__ void update_x(Plane p, int n, double t, double alpha) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= n) return;
    int4 d = p.item[i];
    double x = p.x[i];
    double q = fmin(p.u[i], fmax(p.l[i], x + t * (dot3(d, p.y) - p.cost[i])));
    double z = 2. * q - x;
    p.x[i] = alpha == 0. ? q : z + alpha * (p.anchor[i] - z);
    add3(d, p.sum, -z);
}

__global__ void update_y(Plane p, int m, double alpha) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= m) return;
    double a = p.y[i] + (alpha == 0. ? 1. : 2.) * p.step[i] * p.sum[i];
    p.y[i] = a + alpha * (p.old[i] - a);
    p.sum[i] = p.base[i];
    if (alpha == 0.) p.change[i] = a - p.old[i];
}

__global__ void save(Plane p, int n, double *x) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < n) x[p.item[i].w] = p.x[i];
}

__global__ void lift(Incidence a, Plane p, const double *x, double *y, double *z) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < a.m) y[j] = p.y[j] * a.sign[j];
    if (j < a.n) {
        double g = a.c[j] - dot3(a.index[j], p.y);
        z[j] = (g > 0. ? x[j] == a.l[j] : x[j] == a.u[j]) ? g : 0.;
    }
}

inline bool eligible(const LP_info_gpu &raw) {
    return raw.n >= 100000 && raw.n <= 25000000 && raw.m >= 100 && raw.n >= 8LL * raw.m && raw.A &&
           raw.A->numElements == 3LL * raw.n && raw.A->rowPtr && raw.A->colIndex && raw.A->value && raw.l &&
           raw.u && raw.c && raw.AL && raw.AU && !raw.A->rowPtr64 && !raw.A->colIndex64;
}

inline bool run(const LP_info_gpu &raw, double *x, double *y, double *z, double limit) {
    if (!eligible(raw)) return false;
    int n = raw.n, m = raw.m;
    auto tic = std::chrono::steady_clock::now();
    auto seconds = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    };
    Buffer<int4> index(n), active_set(n);
    Buffer<int> signs(m);
    Buffer<Metric> info(1);
    index.zero_async(n);
    info.zero_async(1);
    Incidence a{n,
                m,
                int(raw.A->numElements),
                raw.A->rowPtr,
                raw.A->colIndex,
                raw.A->value,
                raw.l,
                raw.u,
                raw.c,
                raw.AL,
                raw.AU,
                signs.p,
                index.p,
                info.p};
    incidence<<<m, nt>>>(a);
    if (info.get().bad) return false;
    seed<<<blocks(n), nt>>>(a, x);
    auto d = info.get();
    if (d.bad || !(d.width > 0.) || !std::isfinite(d.width + d.cost)) return false;
    const double price = d.cost / (3. * d.width);
    // Convert the uniformly scaled pilot and buffer sizes to physical units.
    double ratio = std::abs(price);
    if (!(ratio > 0.) || !std::isfinite(ratio)) return false;
    Buffer<double> state(n), start(n), l(n), u(n), cost(n);
    Buffer<double> yy(m), old(m), change(m), base(m), sum(m), step(m);
    Plane p{active_set.p, state.p, start.p, l.p, u.p, cost.p, yy.p, old.p, change.p, base.p, sum.p, step.p};
    // A few more restricted sweeps with a larger primal step reduce the
    // largest remaining stationarity defects after the RMS error is small.
    for (int ep = 0; ep < 14; ep++) {
        double t = ep < 4 ? .5 : ep < 7 ? 1. : ep < 9 ? 2. : 3.;
        int span = ep == 0 ? 24 : ep == 1 ? 60 : ep < 4 ? 120 : ep < 7 ? 240 : 450;
        double zone = ep == 0 ? INFINITY : ratio * std::max(.00225, .18 * std::pow(.44, ep - 1));
        info.zero_async(1);
        init_rows<<<blocks(m), nt>>>(a, p, price, !ep);
        active<<<blocks(n), nt>>>(a, p, x, zone);
        int size = info.get().count;
        if (size <= 0 || size > n || seconds() > limit) return false;
        diagonal<<<blocks(m), nt>>>(p, m, t);
        for (int k = 1; k <= span; k++) {
            double alpha = k == span ? 0. : 1. / (k + 1.);
            update_x<<<blocks(size), nt>>>(p, size, t, alpha);
            update_y<<<blocks(m), nt>>>(p, m, alpha);
        }
        save<<<blocks(size), nt>>>(p, size, x);
        checked(cudaGetLastError());
    }
    lift<<<blocks(n), nt>>>(a, p, x, y, z);
    checked(cudaGetLastError());
    return true;
}
} // namespace ihpr_triplet
