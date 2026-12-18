#pragma once
#include "master.cuh"

namespace ihpr_star {
namespace walks {
using Money = long long;
constexpr Money unit = 1LL << 34, infty = 1LL << 55;

struct Output {
    double *x, *y, *z;
};

struct Incidence {
    Money cost;
    int other, negative;
};

struct Prices {
    Money *price, *charge;
    Incidence *entry;
    int *changed;
};

__global__ void quantize(Graph g, Raw a, Iterate it, Prices p, Output out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.nc) return;
    double z = it.price[i];
    if (!isfinite(z) || z < 0. || z > 8.) {
        a.bad(41);
        z = 0.;
    }
    Money m = llround(z * unit);
    p.price[g.cap[i]] = m;
    out.y[g.cap[i]] = -double(m) / unit;
}

__global__ void split_cost(Graph g, Raw a, Prices p, Output out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.ng) return;
    int j = g.centers[i], n = a.copies[j];
    int2 u = g.ends[j];
    Money available = unit + (u.x ? p.price[u.x - 1] : 0) + (u.y ? p.price[u.y - 1] : 0);
    Money charge = n ? available / n : 0;
    double val = out.x[j];
    if (!isfinite(val) || val < 0. || val > 1. + 1.e-10) a.bad(42);
    val = out.x[j] = fmin(1., val);
    out.z[j] = double(available - charge * n) / unit;
    for (int k = 0; k < g.cnt[j]; k++) {
        int f = g.group[j].leaf[k];
        bool productive = a.leaf[f] >= 0;
        p.charge[f] = productive ? charge : 0;
        out.x[f] = productive ? val : 0.;
        out.y[g.link[f]] = -double(p.charge[f]) / unit;
    }
}

__global__ void full_arcs(Graph g, Raw a, Prices p, longlong2 *seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    int row = g.eq[i];
    seed[i] = make_longlong2(infty, infty);
    for (int k = g.ptr[row]; k < g.ptr[row + 1]; k++) {
        int f = g.idx[k];
        int2 e = g.ends[f];
        int j = abs(e.x) == row + 1 ? e.y : e.x;
        int other = j > 0 ? a.eq_id[j - 1] + 1 : (j < 0 ? -a.eq_id[-j - 1] - 1 : 0);
        p.entry[k] = {p.charge[f], other, g.val[k] < 0.};
    }
}

// Shortest labels are integral. Every unit of objective represents 2^34
// ticks. The work guard bounds the length of every propagated path.
__global__ void relax(Graph g, Raw a, Prices p, const longlong2 *src, longlong2 *dst, bool record) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    int r = g.eq[i];
    longlong2 old = src[i], u = old;
    for (int k = g.ptr[r]; k < g.ptr[r + 1]; k++) {
        auto e = p.entry[k];
        Money h = e.other == 0 ? 0 : (e.other > 0 ? src[e.other - 1].y : src[-e.other - 1].x);
        h += e.cost;
        if (e.negative) {
            if (h < u.y) u.y = h;
        } else if (h < u.x)
            u.x = h;
    }
    dst[i] = u;
    if (record && (old.x != u.x || old.y != u.y)) atomicExch(p.changed, 1);
}

__global__ void impose(Graph g, Raw a, longlong2 *values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    Money value = g.al[g.eq[i]] == 1. ? values[i].x : 0;
    if (value >= infty || value < 0) a.bad(43);
    values[i] = make_longlong2(0, -value);
}

__global__ void prices_to_rows(Graph g, Raw a, const longlong2 *values, Output out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    auto d = values[i];
    if (d.x > 0 || d.y > 0 || (d.x && d.y) || d.x <= -infty || d.y <= -infty) a.bad(44);
    out.y[g.eq[i]] = double(d.x - d.y) / unit;
}

__global__ void original_slack(Graph g, Raw a, Prices p, Output out) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.cnt[j]) return;
    double z = double(p.charge[j]) / unit - dot(out.y, g.ends[j]);
    if (z < 0. || !isfinite(z)) a.bad(45);
    out.z[j] = z;
}

inline int propagate(Graph g, Raw a, Prices p, Buffer<longlong2> &U, Buffer<longlong2> &V) {
    for (int round = 0; round < depth_limit; round += 8) {
        checked(cudaMemsetAsync(p.changed, 0, sizeof(int)));
        for (int k = 0; k < 8; k++) {
            relax<<<blocks(a.n), nt>>>(g, a, p, U.p, V.p, k == 7);
            U.swap(V);
        }
        checked(cudaGetLastError());
        int changed = 0;
        checked(cudaMemcpy(&changed, p.changed, sizeof(int), cudaMemcpyDeviceToHost));
        if (!changed) return round + 8;
    }
    return -1;
}

struct Certificate {
    Buffer<double> x, y, z;
    int radius = 0, extension = 0;

    bool lift(Graph g, Network &w, const Master &master, int nnz) {
        Raw a = w.a;
        x.allocate(g.n);
        y.allocate(g.m);
        z.allocate(g.n);
        x.fill_all();
        y.fill_all();
        z.fill_all();
        Output result{x.p, y.p, z.p};
        Buffer<Money> price(g.m), charge(g.n);
        Buffer<Incidence> edges(nnz);
        Buffer<longlong2> U(a.n), V(a.n);
        Buffer<int> changed(1);
        Prices p{price.p, charge.p, edges.p, changed.p};
        accumulate<<<blocks(w.t.n), nt>>>(w.t, master.x, x.p);
        quantize<<<blocks(a.nc), nt>>>(g, a, master.x, p, result);
        split_cost<<<blocks(a.ng), nt>>>(g, a, p, result);
        if (!w.refresh()) return false;
        full_arcs<<<blocks(a.n), nt>>>(g, a, p, U.p);
        checked(cudaGetLastError());
        radius = propagate(g, a, p, U, V);
        if (radius < 0) return false;
        impose<<<blocks(a.n), nt>>>(g, a, U.p);
        if (!w.refresh()) return false;
        extension = propagate(g, a, p, U, V);
        if (extension < 0) return false;
        prices_to_rows<<<blocks(a.n), nt>>>(g, a, U.p, result);
        original_slack<<<blocks(g.n), nt>>>(g, a, p, result);
        return w.refresh();
    }
};
} // namespace walks
} // namespace ihpr_star
