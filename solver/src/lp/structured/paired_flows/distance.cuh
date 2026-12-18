#pragma once
#include "project.cuh"

namespace ihpr_star::branching::split {
constexpr double quanta = 17179869184.;

struct Potential {
    Word *suffix, *prefix;
    Four *length;
};

struct Deficit {
    double net, sum, peak, charge;
    int bad, difficult, pairs;
};

template <bool F> __global__ void seed_path(PairMap p, int n, Weighted t, Queue q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int k = 0; k < p.dim[i]; k++) {
        int u = F ? p.source[i] : p.sinks[4 * i + k];
        t.offer(q, 0, p.node[u] * 4 + k, 0);
    }
}

template <bool F>
__global__ void length_path(Labels a, Weighted t, Potential d, Queue q, Queue next, int n, int epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int id = q.ids[i], v = id >> 2, k = id & 3;
    Word w = atomicAdd(t.label + id, 0ULL);
    auto adj = F ? a.out : a.in;
    for (int j = adj.offset[v]; j < adj.offset[v + 1]; j++) {
        int arc = adj.arc[j];
        auto e = a.edge[arc];
        if (!(e.mask & (1 << k))) continue;
        int u = F ? e.v : e.u;
        Word h = Word(d.length[arc].v[k] * quanta);
        t.offer(next, epoch, u * 4 + k, w + h);
    }
}

__global__ void net(Envelope e, Potential d, PairMap p, const double *price, int n, int nc, Deficit *q,
                    double cut) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nc) atomicAdd(&q->charge, price[i]);
    if (i >= n || !p.dim[i]) return;
    double cost = 0.;
    int s = p.node[p.source[i]];
    for (int k = 0; k < p.dim[i]; k++) {
        Word w = d.suffix[4 * s + k];
        if (w >= top) {
            atomicMax(&q->bad, 1);
            return;
        }
        cost += double(w) / quanta;
    }
    double miss = e.goal[i] - cost;
    e.delta[i] = miss;
    if (miss > 0.) {
        atomicAdd(&q->sum, miss);
        atomicMax(reinterpret_cast<Word *>(&q->peak), Word(__double_as_longlong(miss)));
        if (miss > cut) atomicAdd(&q->difficult, 1);
    }
    atomicAdd(&q->net, cost);
}

__global__ void admit(Labels a, PairMap p, Envelope e, Potential d, int *mask, int n, Deficit *q,
                      double cut, double ratio, double pad) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    auto arc = a.edge[j];
    int id = a.node[arc.u].root;
    double over = e.delta[id];
    if (over <= cut) return;
    Word band = Word(ceil(quanta * fmax(pad, ratio * over)));
    int s = p.node[p.source[id]], old = mask[j], keep = old;
    for (int h = arc.mask & ~old; h; h &= h - 1) {
        int k = __ffs(h) - 1;
        Word start = d.prefix[4 * arc.u + k], end = d.suffix[4 * arc.v + k];
        if (start >= top || end >= top) continue;
        Word sum = start + end + Word(d.length[j].v[k] * quanta), best = d.suffix[4 * s + k];
        if (sum < best) atomicMax(&q->bad, 2);
        if (sum <= best + band) keep |= 1 << k;
    }
    if (old != keep) {
        mask[j] = keep;
        atomicAdd(&q->pairs, __popc(old ^ keep));
    }
}

struct Distances {
    Buffer<Word> suffix, prefix;
    Buffer<Deficit> stats;
    Deficit h{};
    Potential d{};
    int forward = 0, reverse = 0;

    void init(const Network &g, Four *length) {
        int n = 4 * g.report.vertices;
        suffix.allocate(n);
        prefix.allocate(n);
        stats.allocate(1);
        d = {suffix.p, prefix.p, length};
    }

    template <bool F> bool distances(const Network &g, Labels a, Pricing &engine) {
        auto t = engine.t;
        t.label = F ? d.prefix : d.suffix;
        checked(cudaMemset(t.label, 255, sizeof(Word) * 4 * g.report.vertices));
        engine.mark.fill_all(255);
        engine.len.fill_all();
        Queue x{engine.qa.p, engine.len.p}, y{engine.qb.p, engine.len.p + 1};
        seed_path<F><<<blocks(g.a.n), nt>>>(g.p, g.a.n, t, x);
        int &steps = F ? forward : reverse;
        for (steps = 0; steps < 1536; steps++) {
            int n = 0;
            checked(cudaMemcpy(&n, x.length, sizeof(int), cudaMemcpyDeviceToHost));
            if (!n) return true;
            if (n < 0 || n > 4 * g.report.vertices) return false;
            checked(cudaMemsetAsync(y.length, 0, sizeof(int)));
            length_path<F><<<blocks(n), nt>>>(a, t, d, x, y, n, steps + 1);
            std::swap(x, y);
        }
        return false;
    }

    bool assess(const Network &g, Labels a, Pricing &engine, Envelope e, const double *price,
                int *mask = nullptr, double cut = .002, double ratio = .8, double pad = .001) {
        stats.fill_all();
        if (!distances<false>(g, a, engine)) return false;
        net<<<blocks(std::max(g.a.n, g.a.nc)), nt>>>(e, d, g.p, price, g.a.n, g.a.nc, stats.p, cut);
        if (mask) {
            if (!distances<true>(g, a, engine)) return false;
            admit<<<blocks(g.report.arcs), nt>>>(a, g.p, e, d, mask, g.report.arcs, stats.p, cut, ratio,
                                                 pad);
        }
        checked(cudaGetLastError());
        h = stats.get();
        return !h.bad && std::isfinite(h.net + h.charge + h.sum);
    }
};
} // namespace ihpr_star::branching::split
