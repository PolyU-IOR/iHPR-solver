#pragma once
#include "envelope.cuh"

namespace ihpr_star::branching::split {
struct Four {
    double v[4];
};

struct Counts {
    int vertices, edges, bad;
};

struct Table {
    Four *prev, *now, *acc, *g, *length;
    int *vertices, *edges;
    Counts *info;
};

// The graph is a disjoint union over roots. Suffix prices provide an
// independent lower bound for each root. Delay further length updates
// on any root with a sufficiently small upper minus lower bound.
__global__ void pack(Labels a, PairMap p, Table t, int nv, int ne, const double *miss, double tol) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nv && p.dim[a.node[i].root] > 1 && (!miss || miss[a.node[i].root] > tol))
        t.vertices[atomicAdd(&t.info->vertices, 1)] = i;
    if (i < ne && p.dim[a.node[a.edge[i].u].root] > 1 && (!miss || miss[a.node[a.edge[i].u].root] > tol))
        t.edges[atomicAdd(&t.info->edges, 1)] = i;
}

__device__ inline void clip_local(Labels a, PairMap p, Envelope e, int i, int passes, Four &x) {
    int root = a.node[i].root, k = p.dim[root], last = (1 << k) - 1;
    double h = e.goal[root];
    for (int l = 0; l < passes; l++) {
        for (int r = 1; r <= last; r++) {
            int s = (l & 1) ? last + 1 - r : r;
            double lo = h - double(e.outer[16 * i + s]) / units, hi = double(e.back[16 * i + s]) / units;
            double sum = 0.;
            for (int u = s; u; u &= u - 1)
                sum += x.v[__ffs(u) - 1];
            double diff = sum - fmax(fmin(lo, hi), fmin(hi, sum));
            if (diff != 0.) {
                diff /= __popc(s);
                for (int u = s; u; u &= u - 1)
                    x.v[__ffs(u) - 1] -= diff;
            }
        }
    }
    double total = 0.;
    for (int j = 0; j < k; j++) {
        if (p.node[p.sinks[4 * root + j]] == i) x.v[j] = 0.;
        total += x.v[j];
    }
    if (p.node[p.source[root]] == i)
        for (int j = 0; j < k; j++)
            x.v[j] += (h - total) / k;
}

__global__ void guess(Labels a, PairMap p, Envelope e, Table t, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int i = t.vertices[j], root = a.node[i].root, k = p.dim[root], s = p.node[p.source[root]];
    Four x{};
    double sum = 0.;
    for (int h = 0; h < k; h++) {
        double end = double(e.back[16 * i + (1 << h)]) / units;
        double start = double(e.back[16 * s + (1 << h)]) / units;
        x.v[h] = fmin(end, start) - start;
        sum += x.v[h];
    }
    double common = (sum + fmin(e.goal[root], double(e.outer[16 * i + (1 << k) - 1]) / units)) / k;
    for (int h = 0; h < k; h++)
        x.v[h] -= common;
    clip_local(a, p, e, i, 12, x);
    t.prev[i] = t.now[i] = x;
}

__global__ void extrapolate(Table t, int n, double alpha) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int i = t.vertices[j];
    Four x = t.now[i], old = t.prev[i];
    for (int k = 0; k < 4; k++)
        x.v[k] += alpha * (x.v[k] - old.v[k]);
    t.acc[i] = x;
    t.g[i] = {};
}

// Sorting network for the four nonnegative potential drops. This comparison
// is shared by the pricing and projection passes. Preserve IEEE fmin/fmax.
__device__ __forceinline__ void descending(double &x, double &y) {
    const double first = x;
    x = fmax(first, y);
    y = fmin(first, y);
}

template <bool Write> __global__ void gradient(Labels a, PairMap p, Envelope e, Table t, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = Write ? i : t.edges[i];
    auto edge = a.edge[j];
    int u = edge.u, v = edge.v, k = p.dim[a.node[u].root];
    double w = e.charge[j];
    if (k == 1) {
        if (Write) t.length[j] = {{w, 0., 0., 0.}};
        return;
    }
    Four x = Write ? t.now[u] : t.acc[u], y = Write ? t.now[v] : t.acc[v];
    Four d{};
    double sum = 0.;
    for (int h = 0; h < k; h++) {
        d.v[h] = fmax(0., x.v[h] - y.v[h]);
        sum += d.v[h];
    }
    if (sum <= w) {
        if (Write) {
            for (int h = 0; h < k; h++)
                d.v[h] += (w - sum) / k;
            t.length[j] = d;
        }
        return;
    }
    double z[4] = {d.v[0], d.v[1], d.v[2], d.v[3]};
    descending(z[0], z[1]);
    descending(z[2], z[3]);
    descending(z[0], z[2]);
    descending(z[1], z[3]);
    descending(z[1], z[2]);
    double excess = -w, threshold = 0.;
    for (int h = 0; h < k; h++) {
        excess += z[h];
        threshold = fmax(threshold, excess / (h + 1));
    }
    for (int h = 0; h < k; h++) {
        double r = fmin(d.v[h], threshold);
        if (Write)
            d.v[h] -= r;
        else if (r > 0.) {
            atomicAdd(&t.g[u].v[h], r);
            atomicAdd(&t.g[v].v[h], -r);
        }
    }
    if (Write) t.length[j] = d;
}

__global__ void correct(Labels a, PairMap p, Envelope e, Table t, int n, double rate) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    int i = t.vertices[j];
    Four x = t.acc[i], g = t.g[i];
    int degree = (a.in.offset[i + 1] - a.in.offset[i]) + (a.out.offset[i + 1] - a.out.offset[i]);
    double weight = rate / max(1, degree);
    for (int k = 0; k < 4; k++)
        x.v[k] -= weight * g.v[k];
    clip_local(a, p, e, i, 1, x);
    t.prev[i] = t.now[i];
    t.now[i] = x;
}

struct Projection {
    Buffer<Four> prev, now, acc, g, length;
    Buffer<int> vertices, edges;
    Buffer<Counts> info;
    Table t{};
    Counts h{};
    int iter = 0;
    double rate = .75, decay = 3.;

    void init(const Network &H) {
        int n = H.report.vertices, m = H.report.arcs;
        prev.allocate(n);
        now.allocate(n);
        acc.allocate(n);
        g.allocate(n);
        length.allocate(m);
        vertices.allocate(n);
        edges.allocate(m);
        info.allocate(1);
        info.fill_all();
        t = {prev.p, now.p, acc.p, g.p, length.p, vertices.p, edges.p, info.p};
    }

    void activate(const Network &H, Labels a, const double *miss = nullptr, double tol = 0.) {
        int n = H.report.vertices, m = H.report.arcs;
        info.fill_all();
        pack<<<blocks(std::max(n, m)), nt>>>(a, H.p, t, n, m, miss, tol);
        h = info.get();
    }

    void first(const Network &H, Labels a, Envelope e) {
        iter = 0;
        activate(H, a);
        if (h.vertices) guess<<<blocks(h.vertices), nt>>>(a, H.p, e, t, h.vertices);
    }

    void solve(const Network &H, Labels a, Envelope e, int steps) {
        if (h.vertices && h.edges)
            for (; iter < steps; iter++) {
                extrapolate<<<blocks(h.vertices), nt>>>(t, h.vertices, iter / (iter + decay));
                gradient<false><<<blocks(h.edges), nt>>>(a, H.p, e, t, h.edges);
                correct<<<blocks(h.vertices), nt>>>(a, H.p, e, t, h.vertices, rate);
            }
        gradient<true><<<blocks(H.report.arcs), nt>>>(a, H.p, e, t, H.report.arcs);
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_star::branching::split
