#pragma once
#include "sparse_newton.cuh"
#include <vector>
#include <cstdint>

namespace ihpr_newton::forest {
// Construct the symbolic part of a parallel sparse / dense Cholesky
// factorization from a triangular CSR normal matrix. No host ordering.
using Key = unsigned long long;
constexpr int limit = 144, slots = 1 << 23, max_n = 180000, max_off = 6000000;
constexpr int max_pairs = 65000000;

struct Totals {
    int bad, edges, count, entries, updates, keep, packed;
};

struct Batch {
    int start, len;
};

struct Job {
    int node, len, first, write;
};

struct Plan {
    int n, *raw;
    int2 *edge, *tail;
    int *write, *dense_id, *node;
    Job *job;
    Totals *t;

    __device__ void fail(int c) const { atomicMax(&t->bad, c); }
};

__device__ inline unsigned mix_hash(unsigned h) {
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}

struct Graph {
    Key *key;
    int *degree, *head, *next, *dead, *pick;

    __device__ int add(const Plan &p, int x, int y) const {
        if (x == y) return slots + x;
        int i = max(x, y), j = min(x, y);
        Key k = (Key(i) << 32) | Key(j);
        unsigned pos = mix_hash(mix_hash(i) ^ j) & (slots - 1);
        for (int n = 0; n < 128; n++, pos = (pos + 1) & (slots - 1)) {
            Key v = atomicCAS(&key[pos], 0ULL, k);
            if (v == k) return int(pos);
            if (v) continue;
            // Only the winning lane links the two endpoint lists.
            // Neighbors are never read before the next CUDA kernel.
            next[2 * pos] = atomicExch(head + i, 2 * pos);
            next[2 * pos + 1] = atomicExch(head + j, 2 * pos + 1);
            atomicAdd(degree + i, 1);
            atomicAdd(degree + j, 1);
            if (atomicAdd(&p.t->edges, 1) >= max_off) p.fail(1);
            return int(pos);
        }
        p.fail(2);
        return 0;
    }

    __device__ int other(int k) const {
        auto v = key[k / 2];
        return k % 2 ? int(v >> 32) : int(unsigned(v));
    }

    __device__ Key rank(int i, int seed) const {
        int d = degree[i];
        if (d > limit) return ~0ULL;
        unsigned a = mix_hash(unsigned(i) ^ unsigned(seed));
        return (Key((d + 1) * (8192 + int(a % 1229))) << 32) | Key(i);
    }
};

__global__ void load_graph(Plan p, Graph g, const int *row, const int *col) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= p.n) return;
    for (int k = row[i] + threadIdx.x % 32; k < row[i + 1]; k += 32)
        p.raw[k] = g.add(p, i, col[k]);
}

__global__ void choose(Plan p, Graph g, int seed, int bound) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= p.n) return;
    g.pick[i] = 0;
    if (g.dead[i] || g.degree[i] > bound) return;
    Key v = g.rank(i, seed);
    for (int k = g.head[i]; k != -1; k = g.next[k]) {
        int j = g.other(k);
        if (!g.dead[j] && g.rank(j, seed) < v) return;
    }
    g.pick[i] = 1;
}

__global__ void schedule(Plan p, Graph g) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= p.n || !g.pick[i]) return;
    int d = g.degree[i];
    if (d < 0 || d > limit) {
        p.fail(3);
        return;
    }
    int id = atomicAdd(&p.t->count, 1);
    int start = atomicAdd(&p.t->entries, d);
    int w = d * (d - 1) / 2;
    int write = atomicAdd(&p.t->updates, w);
    if (start + d > max_off || write + w > max_pairs) {
        p.fail(4);
        return;
    }
    p.job[id] = {i, d, start, write};
    int count = 0;
    for (int k = g.head[i]; k != -1; k = g.next[k]) {
        int j = g.other(k);
        if (g.dead[j]) continue;
        if (g.pick[j] || count >= d) {
            p.fail(5);
            return;
        }
        p.edge[start + count++] = make_int2(j, k / 2);
        atomicSub(g.degree + j, 1);
    }
    if (count != d) p.fail(6);
}

__global__ void complete(Plan p, Graph g, int first) {
    auto j = p.job[first + blockIdx.x];
    if (!threadIdx.x) g.dead[j.node] = 1;
    // Linearize the lower triangular rank-one update.
    int count = j.len * (j.len - 1) / 2;
    for (int k = threadIdx.x; k < count; k += nt) {
        int r = int(.5f + sqrtf(2.f * k + .25f)), c = k - r * (r - 1) / 2;
        int u = p.edge[j.first + r].x, v = p.edge[j.first + c].x;
        p.write[j.write + k] = g.add(p, u, v);
    }
}

__global__ void remainder(Plan p, Graph g) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= p.n) return;
    int id = g.dead[i] ? -1 : atomicAdd(&p.t->keep, 1);
    p.dense_id[i] = id;
    if (id >= 0) p.node[id] = i;
}

__global__ void pack(Plan p, Graph g, int m, int *indices) {
    int pos = blockIdx.x * nt + threadIdx.x;
    if (pos >= slots || !g.key[pos]) return;
    auto k = g.key[pos];
    int u = p.dense_id[int(k >> 32)], v = p.dense_id[int(unsigned(k))];
    if (u < 0 || v < 0) return;
    int i = max(u, v), j = min(u, v);
    int out = atomicAdd(&p.t->packed, 1);
    if (indices) {
        indices[out] = pos;
        p.tail[out] = make_int2(i, j);
    } else
        p.tail[out] = make_int2(pos, i + j * m);
}

struct Symbolic {
    Plan p{};
    Totals h{};
    std::vector<Batch> layers;
    Buffer<int> raw, write, dense_id, node, sparse_index;
    Buffer<int2> edge, tail;
    Buffer<Job> job;
    Buffer<Totals> total;

    bool ok() {
        checked(cudaGetLastError());
        h = total.get();
        return h.bad == 0;
    }

    bool build(const dss::Pattern &a, int target = 4096, int bound = limit, bool sparse = false) {
        int n = a.m;
        if (n < 1 || n > (sparse ? 450000 : max_n) || a.nnz > max_off || bound > limit || bound < 1)
            return false;
        size_t free = 0, all = 0;
        checked(cudaMemGetInfo(&free, &all));
        if (free < 2400000000ULL) return false;
        raw.allocate(a.nnz);
        edge.allocate(max_off);
        dense_id.allocate(n);
        node.allocate(n);
        write.allocate(max_pairs);
        job.allocate(n);
        total.allocate(1);
        total.zero_async(1);
        p = {n, raw.p, edge.p, nullptr, write.p, dense_id.p, node.p, job.p, total.p};
        Buffer<Key> key(slots);
        key.zero_async(slots);
        Buffer<int> degree(n), head(n), next(2 * slots), dead(n), pick(n);
        degree.zero_async(n);
        dead.zero_async(n);
        checked(cudaMemset(head.p, -1, n * sizeof(int)));
        Graph g{key.p, degree.p, head.p, next.p, dead.p, pick.p};
        load_graph<<<blocks(n * 32), nt>>>(p, g, a.rows.p, a.cols.p);
        if (!ok()) return false;
        while (n - h.count > target && layers.size() < 60) {
            int first = h.count;
            choose<<<blocks(n), nt>>>(p, g, 0x614072 + int(layers.size()), bound);
            schedule<<<blocks(n), nt>>>(p, g);
            if (!ok()) return false;
            int len = h.count - first;
            if (!len) break;
            layers.push_back({first, len});
            complete<<<len, nt>>>(p, g, first);
            if (!ok()) return false;
            if ((len < 8 && n - h.count < 5200) || (sparse && len < 180)) break;
        }
        remainder<<<blocks(n), nt>>>(p, g);
        if (!ok() || h.keep < 1 || (!sparse && h.keep > 5400) || h.keep + h.count != n) return false;
        tail.allocate(std::max(1, h.edges));
        p.tail = tail.p;
        if (sparse) sparse_index.allocate(std::max(1, h.edges));
        pack<<<blocks(slots), nt>>>(p, g, h.keep, sparse ? sparse_index.p : nullptr);
        return ok() && h.packed + h.entries == h.edges;
    }
};
} // namespace ihpr_newton::forest
