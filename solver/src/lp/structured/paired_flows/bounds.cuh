#pragma once
#include "network.cuh"

namespace ihpr_star::branching {
constexpr int infinity_cost = 0x3f3f3f3f;

struct Adj {
    int *offset, *arc;
};

struct Labels {
    const Node *node;
    const Edge *edge;
    Adj in, out;
    int *distance, *slack, *stamp;
    int width;
    const int *widths;

    __device__ int budget(int v) const { return widths ? widths[node[v].root] : width; }
};

struct Work {
    int *values, *stamp;
    Queue out;
    int epoch;

    // A prefix can reach the same site using different integer detours.
    // Retain the attainable set, not a dense interval above its minimum.
    __device__ void send(int i, int mask, int extra, int budget) const {
        if (extra < 0 || extra > budget) return;
        unsigned v = (unsigned(mask) << extra) & ((1u << (budget + 1)) - 1);
        if (v && (unsigned(atomicOr(values + i, int(v))) & v) != v && atomicExch(stamp + i, epoch) != epoch)
            walks::push(out, i);
    }

    __device__ void offer(int i, int cost) const {
        if (atomicMin(values + i, cost) > cost && atomicExch(stamp + i, epoch) != epoch)
            walks::push(out, i);
    }
};

__global__ void adjacency(Labels a, int ne, int *in = nullptr) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= ne) return;
    auto e = a.edge[j];
    if (!in) {
        atomicAdd(a.in.offset + e.v, 1);
        atomicAdd(a.out.offset + e.u, 1);
    } else {
        a.in.arc[a.in.offset[e.v] + atomicAdd(in + e.v, 1)] = j;
    }
}

struct Tally {
    int bad, classes, cost, depth, sites, states, transitions;
};

template <bool Forward> __global__ void start_cost(PairMap p, Labels a, int n, Work w, Tally *t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p.dim[i]) return;
    int k = p.dim[i];
    if (Forward) {
        int root = p.node[p.source[i]] * 16 + (1 << k) - 1;
        int cost = a.distance[root];
        if (cost >= infinity_cost || cost > 16384) {
            atomicMax(&t->bad, 1);
            return;
        }
        atomicAdd(&t->cost, cost);
        atomicAdd(&t->classes, 1);
        w.send(root, 1, 0, a.budget(root >> 4));
    } else
        for (int j = 0; j < k; j++)
            w.offer(p.node[p.sinks[4 * i + j]] * 16 + (1 << j), 0);
}

template <bool Forward> __global__ void propagate(Labels a, Work w, const int *keys, int n) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    int id = keys[k], v = id >> 4, s = id & 15;
    int cost = atomicAdd(w.values + id, 0);
    auto adj = Forward ? a.out : a.in;
    int d = Forward ? a.distance[id] : 0;
    if (Forward && !d) return;
    for (int j = adj.offset[v]; j < adj.offset[v + 1]; j++) {
        auto e = a.edge[adj.arc[j]];
        if ((e.mask & s) != s) continue;
        int b = 16 * (Forward ? e.v : e.u) + s;
        if (Forward) {
            int extra = 1 + a.distance[b] - d;
            w.send(b, cost, extra, a.budget(v));
        } else
            w.offer(b, cost + 1);
    }
    if (Forward) {
        for (int h = (s - 1) & s; h; h = (h - 1) & s) {
            int b = 16 * v + h;
            int extra = a.distance[b] + a.distance[16 * v + (s ^ h)] - d;
            w.send(b, cost, extra, a.budget(v));
        }
    } else {
        int rest = a.node[v].colors & ~s;
        for (int h = rest; h; h = (h - 1) & rest) {
            int z = atomicAdd(w.values + 16 * v + h, 0);
            if (z < infinity_cost) w.offer(16 * v + (s | h), cost + z);
        }
    }
}

__global__ void inspect(Labels a, int n, Tally *t) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= n || !a.slack[id]) return;
    int l = __ffs(a.slack[id]) - 1, d = a.distance[id], s = id & 15, v = id >> 4;
    if (l < 0 || d >= infinity_cost || s == 0 || (!d && (s & (s - 1)))) {
        atomicMax(&t->bad, 2);
        return;
    }
    int levels = a.budget(v) + 1 - l;
    atomicAdd(&t->sites, 1);
    atomicMax(&t->depth, d + levels - 1);
    atomicAdd(&t->states, __popc(a.slack[id]));
    if (!d) return;
    int options = 0, best = infinity_cost;
    for (int h = (s - 1) & s; h; h = (h - 1) & s)
        if (h < (s ^ h)) {
            int add = a.distance[16 * v + h] + a.distance[16 * v + (s ^ h)] - d;
            best = min(best, add);
            if (add < 0) {
                atomicMax(&t->bad, 3);
                return;
            }
            if (add <= a.budget(v)) options += __popc(a.slack[id] & ((1u << (a.budget(v) - add + 1)) - 1));
        }
    for (int j = a.out.offset[v]; j < a.out.offset[v + 1]; j++) {
        auto e = a.edge[a.out.arc[j]];
        if ((e.mask & s) != s) continue;
        int add = 1 + a.distance[16 * e.v + s] - d;
        best = min(best, add);
        if (add < 0) {
            atomicMax(&t->bad, 3);
            return;
        }
        if (add <= a.budget(v)) options += __popc(a.slack[id] & ((1u << (a.budget(v) - add + 1)) - 1));
    }
    if (best != 0) atomicMax(&t->bad, 3);
    atomicAdd(&t->transitions, options);
}

struct Bounds {
    Labels a{};
    Buffer<int> in, out, back, dist, slack;
    Buffer<Tally> tally;
    Tally h{};
    int steps[2]{};

    template <bool Forward> bool solve(const Network &g, Queue x, Queue y) {
        Work w{Forward ? a.slack : a.distance, a.stamp, x, Forward ? 2048 : 0};
        checked(cudaMemsetAsync(x.length, 0, sizeof(int)));
        start_cost<Forward><<<blocks(g.a.n), nt>>>(g.p, a, g.a.n, w, tally.p);
        for (int it = 0; it < 1024; it++) {
            checked(cudaGetLastError());
            int count;
            checked(cudaMemcpy(&count, x.length, sizeof(int), cudaMemcpyDeviceToHost));
            if (!count) {
                steps[Forward] = it;
                return true;
            }
            if (count < 0 || count > 16 * g.report.vertices) return false;
            checked(cudaMemsetAsync(y.length, 0, sizeof(int)));
            w.out = y;
            w.epoch++;
            propagate<Forward><<<blocks(count), nt>>>(a, w, x.ids, count);
            std::swap(x, y);
        }
        return false;
    }

    bool init(const Network &g, int width, const int *widths = nullptr) {
        int nv = g.report.vertices, ne = g.report.arcs;
        if (!nv || nv > 4000000 || !ne || ne > 12000000 || width < 0 || width > 24 ||
            1LL * nv * (width + 1) > 54000000)
            return false;
        in.allocate(nv + 1);
        in.fill_all();
        out.allocate(nv + 1);
        out.fill_all();
        back.allocate(ne);
        int n = 16 * nv;
        dist.allocate(n);
        dist.fill_all(63);
        slack.allocate(n);
        slack.fill_all();
        tally.allocate(1);
        tally.fill_all();
        Buffer<int> x(n), y(n), length(2), mark(n);
        mark.fill_all(255);
        a = {g.nodes2.p, g.edges2.p, {in.p, back.p}, {out.p, g.outgoing.p}, dist.p, slack.p,
             mark.p,     width,      widths};
        adjacency<<<blocks(ne), nt>>>(a, ne);
        Network::scan(in.p, nv + 1);
        Network::scan(out.p, nv + 1);
        checked(cudaMemsetAsync(x.p, 0, nv * sizeof(int)));
        adjacency<<<blocks(ne), nt>>>(a, ne, x.p);
        Queue xq{x.p, length.p}, yq{y.p, length.p + 1};
        if (!solve<false>(g, xq, yq) || !solve<true>(g, xq, yq)) return false;
        a.stamp = nullptr;
        inspect<<<blocks(n), nt>>>(a, n, tally.p);
        checked(cudaGetLastError());
        h = tally.get();
        return !h.bad && h.classes == g.report.classes && h.cost > 0 && h.states > 0 && h.transitions > 0;
    }
};
} // namespace ihpr_star::branching
