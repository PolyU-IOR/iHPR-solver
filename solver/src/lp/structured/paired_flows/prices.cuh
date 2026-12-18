#pragma once
#include "fit.cuh"

namespace ihpr_star::branching {
// Auxiliary pricing oracle, never an LP certificate. Edge charge is rounded
// upwards with 32 binary fractional bits. The low bits break ties by length.
using Word = unsigned long long;
constexpr Word top = 1ULL << 63;
constexpr double units = 4294967296.;

struct Rates {
    int bad, roots, grow, extra, maxlength;
    double miss, worst;
};

struct Weighted {
    Word *label;
    int *stamp;
    Rates *info;
    int *suggest;

    __device__ void offer(Queue out, int epoch, int id, Word w) const {
        if (w < top && atomicMin(label + id, w) > w && atomicExch(stamp + id, epoch) != epoch)
            walks::push(out, id);
    }
};

__global__ void weighted_seed(PairMap p, int n, Weighted t, Queue out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int j = 0; j < p.dim[i]; j++)
        t.offer(out, 0, p.node[p.sinks[4 * i + j]] * 16 + (1 << j), 0);
}

__global__ void weighted_extend(Labels a, Dp x, Weighted t, int epoch, Queue q, Queue out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int id = q.ids[i], v = id >> 4, s = id & 15;
    Word w = atomicAdd(t.label + id, 0ULL);
    for (int j = a.in.offset[v]; j < a.in.offset[v + 1]; j++) {
        auto e = a.edge[a.in.arc[j]];
        if ((s & e.mask) != s) continue;
        double f = e.first < 0 ? 0. : x.price[e.first], h = e.second < 0 ? 0. : x.price[e.second];
        if (!(f >= 0. && f <= 25. && h >= 0. && h <= 25.)) {
            atomicMax(&t.info->bad, 1);
            continue;
        }
        Word add = (1ULL << 32) + Word(ceil(units * f)) + Word(ceil(units * h));
        t.offer(out, epoch, 16 * e.u + s, w + (add << 16) + 1);
    }
    int rest = a.node[v].colors & ~s;
    for (int h = rest; h; h = (h - 1) & rest) {
        Word b = atomicAdd(t.label + 16 * v + h, 0ULL);
        if (b < top) t.offer(out, epoch, 16 * v + (s | h), w + b);
    }
}

__global__ void weighted_roots(Labels a, Dag d, Dp x, Weighted t, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nr) return;
    int j = d.root[i], id = d.row[j].id;
    Word w = t.label[id];
    if (w >= top) {
        atomicMax(&t.info->bad, 2);
        return;
    }
    int len = int(w & 65535), z = len - a.distance[id];
    double full = double(w >> 16) / units;
    double missed = a.distance[id] + x.opt[j] - full;
    if (z < 0 || missed < -(1.e-8 + 2. * (a.distance[id] + a.width * 4.) / units)) {
        atomicMax(&t.info->bad, 3);
        return;
    }
    int limit = a.budget(id >> 4);
    int widen = missed > 1.e-6 ? max(z + 2, limit + 1) : limit;
    t.suggest[a.node[id >> 4].root] = widen;
    atomicMax(&t.info->maxlength, len);
    atomicAdd(&t.info->roots, 1);
    if (widen > limit) {
        atomicAdd(&t.info->grow, 1);
        atomicMax(&t.info->extra, widen);
    }
    if (missed > 0.) {
        atomicAdd(&t.info->miss, missed);
        atomicMax(reinterpret_cast<Word *>(&t.info->worst), Word(__double_as_longlong(missed)));
    }
}

struct Pricing {
    Buffer<int> mark, suggest, qa, qb, len;
    Buffer<Word> label;
    Buffer<Rates> stats;
    Weighted t{};
    Rates h{};
    int steps = 0;

    void init(const Network &g) {
        int n = 16 * g.report.vertices;
        mark.allocate(n);
        label.allocate(n);
        qa.allocate(n);
        qb.allocate(n);
        len.allocate(2);
        suggest.allocate(g.a.n);
        stats.allocate(1);
        t = {label.p, mark.p, stats.p, suggest.p};
    }

    bool run(const Network &g, const Bounds &b, const Layout &l, const Distribution &f) {
        mark.fill_all(255);
        label.fill_all(255);
        len.fill_all();
        stats.fill_all();
        suggest.fill_all();
        Queue x{qa.p, len.p}, y{qb.p, len.p + 1};
        weighted_seed<<<blocks(g.a.n), nt>>>(g.p, g.a.n, t, x);
        for (steps = 0; steps < 1024; steps++) {
            int count = 0;
            checked(cudaMemcpy(&count, x.length, sizeof(int), cudaMemcpyDeviceToHost));
            if (!count) break;
            if (count < 0 || count > 16 * g.report.vertices) return false;
            checked(cudaMemsetAsync(y.length, 0, sizeof(int)));
            weighted_extend<<<blocks(count), nt>>>(b.a, f.x, t, steps + 1, x, y, count);
            std::swap(x, y);
        }
        if (steps == 1024) return false;
        weighted_roots<<<blocks(g.report.classes), nt>>>(b.a, l.d, f.x, t, g.report.classes);
        checked(cudaGetLastError());
        h = stats.get();
        return h.bad == 0 && h.roots == g.report.classes;
    }
};
} // namespace ihpr_star::branching
