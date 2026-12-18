#pragma once
#include "corridor.cuh"

namespace ihpr_star::branching::split {
// Subset envelopes for recovering nonnegative dual edge lengths. The
// relaxed graph permits all colors on all arcs. Only the final shortest
// path checks restrict each commodity to its actual arcs.
struct Envelope {
    Word *back, *outer;
    double *goal, *charge, *delta;
    int *bad;
};

__device__ inline double rate(Edge e, const double *p) {
    return 1. + (e.first < 0 ? 0. : p[e.first]) + (e.second < 0 ? 0. : p[e.second]);
}

__global__ void edge_prices(Labels a, const double *p, Envelope e, int ne) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ne) return;
    double c = rate(a.edge[j], p);
    if (!(c >= 1. && c <= 128.)) atomicMax(e.bad, 1);
    e.charge[j] = c;
}

template <bool Out> __global__ void launch(PairMap p, int n, Weighted t, Queue q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p.dim[i]) return;
    int k = p.dim[i];
    if (Out)
        t.offer(q, 0, 16 * p.node[p.source[i]] + (1 << k) - 1, 0);
    else
        for (int j = 0; j < k; j++)
            t.offer(q, 0, 16 * p.node[p.sinks[4 * i + j]] + (1 << j), 0);
}

template <bool Out>
__global__ void propagate_all(Labels a, PairMap p, Weighted t, Envelope e, Queue q, Queue next, int n,
                              int epoch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int id = q.ids[i], v = id >> 4, s = id & 15, k = p.dim[a.node[v].root];
    Word d = atomicAdd(t.label + id, 0ULL);
    auto adj = Out ? a.out : a.in;
    for (int j = adj.offset[v]; j < adj.offset[v + 1]; j++) {
        int r = adj.arc[j];
        auto edge = a.edge[r];
        Word w = Word(ceil(e.charge[r] * units));
        t.offer(next, epoch, 16 * (Out ? edge.v : edge.u) + s, d + w);
    }
    if (Out) {
        for (int h = (s - 1) & s; h; h = (h - 1) & s) {
            Word b = e.back[16 * v + (s ^ h)];
            if (b < top) t.offer(next, epoch, 16 * v + h, d + b);
        }
    } else {
        int rest = ((1 << k) - 1) ^ s;
        for (int h = rest; h; h = (h - 1) & rest) {
            Word b = atomicAdd(t.label + 16 * v + h, 0ULL);
            if (b < top) t.offer(next, epoch, 16 * v + (s | h), d + b);
        }
    }
}

__global__ void set_goal(PairMap p, int n, Envelope e, const double *upper) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p.dim[i]) return;
    int s = p.node[p.source[i]], mask = (1 << p.dim[i]) - 1;
    Word w = e.back[16 * s + mask];
    if (w >= top) {
        atomicMax(e.bad, 2);
        return;
    }
    double target = double(w) / units;
    if (upper) target = fmin(target, upper[i]);
    e.goal[i] = target;
}

struct Slabs {
    Buffer<Word> back, outer;
    Buffer<double> goal, charge, delta;
    Buffer<int> bad;
    Envelope e{};
    int reverse = 0, forward = 0;

    template <bool Out> bool sweep(const Network &g, Labels a, Pricing &engine) {
        auto t = engine.t;
        t.label = Out ? e.outer : e.back;
        checked(cudaMemset(t.label, 255, sizeof(Word) * 16 * g.report.vertices));
        engine.mark.fill_all(255);
        engine.len.fill_all();
        Queue x{engine.qa.p, engine.len.p}, y{engine.qb.p, engine.len.p + 1};
        launch<Out><<<blocks(g.a.n), nt>>>(g.p, g.a.n, t, x);
        int &epochs = Out ? forward : reverse;
        for (epochs = 0; epochs < 1536; epochs++) {
            int n = 0;
            checked(cudaMemcpy(&n, x.length, sizeof(int), cudaMemcpyDeviceToHost));
            if (!n) return true;
            if (n < 0 || n > 16 * g.report.vertices) return false;
            checked(cudaMemsetAsync(y.length, 0, sizeof(int)));
            propagate_all<Out><<<blocks(n), nt>>>(a, g.p, t, e, x, y, n, epochs + 1);
            std::swap(x, y);
        }
        return false;
    }

    void init(const Network &g) {
        back.allocate(16 * g.report.vertices);
        outer.allocate(16 * g.report.vertices);
        goal.allocate(g.a.n);
        charge.allocate(g.report.arcs);
        delta.allocate(g.a.n);
        bad.allocate(1);
        e = {back.p, outer.p, goal.p, charge.p, delta.p, bad.p};
    }

    bool bound(const Network &g, Labels a, Pricing &engine, const double *price,
               const double *upper = nullptr) {
        bad.fill_all();
        goal.fill_all();
        delta.fill_all();
        edge_prices<<<blocks(g.report.arcs), nt>>>(a, price, e, g.report.arcs);
        if (bad.get() || !sweep<false>(g, a, engine) || !sweep<true>(g, a, engine)) return false;
        set_goal<<<blocks(g.a.n), nt>>>(g.p, g.a.n, e, upper);
        checked(cudaGetLastError());
        return !bad.get();
    }
};
} // namespace ihpr_star::branching::split
