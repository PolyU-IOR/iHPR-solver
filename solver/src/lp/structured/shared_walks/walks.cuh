#pragma once
#include "incidence.cuh"
#include <cub/device/device_scan.cuh>

namespace ihpr_star {
namespace walks {
// A graph gate can debit the capacity of a paid edge. All arithmetic
// for the walk distribution takes place on the GPU. The final validator
// sees the entire original LP, including discarded arcs and duplicate layers.
constexpr int budget = 2, depth_limit = 512, none = -1;

struct Stats {
    int bad, units, retained, groups, classes, base;
    int states, edges, width, depth;
    int layer[depth_limit + 2];
};

struct Raw {
    int n, ng, nc;
    int *eq_id, *cap_id, *center;
    int *owner, *from, *to, *rep, *leaf, *leader, *copies;
    Stats *info;

    __device__ void bad(int reason) const { atomicMax(&info->bad, reason); }

    __device__ int node(int e) const { return e ? 2 * eq_id[abs(e) - 1] + int(e < 0) : none; }

    __device__ bool active(int a) const { return a >= 0 && from[a] >= 0 && to[a] >= 0; }
};

struct Queue {
    int *ids, *length;
};

__global__ void indexing(Graph g, Raw a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) {
        int r = g.eq[i];
        a.eq_id[r] = i;
        if (g.al[r] != 0. && g.al[r] != 1.) a.bad(10);
        a.rep[i] = i;
    }
    if (i < a.nc) {
        int r = g.cap[i];
        a.cap_id[r] = i;
        if (g.au[r] != 1.) a.bad(11);
    }
    if (i < a.ng) {
        int j = g.centers[i];
        for (int k = 0; k < g.cnt[j]; k++)
            a.center[g.group[j].leaf[k]] = j;
    }
}

__device__ inline void push(Queue q, int v) {
    int at = atomicAdd(q.length, 1);
    q.ids[at] = v;
}

__global__ void seed(Graph g, Raw a, Queue supply, Queue ground) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    int r = g.eq[i];
    if (g.al[r] == 1.) {
        int v = 2 * i + 1;
        a.from[v] = 0;
        a.owner[v] = i;
        push(supply, v);
        atomicAdd(&a.info->units, 1);
    }
    for (int p = g.ptr[r]; p < g.ptr[r + 1]; p++) {
        int e = g.idx[p];
        if (g.ends[e].y) continue;
        // A grounded edge leaves the sign opposite to its row entry.
        int v = 2 * i + int(g.val[p] > 0.);
        if (atomicCAS(a.to + v, none, 1) == none) push(ground, v);
    }
}

template <bool Reverse> __global__ void extend(Graph g, Raw a, Queue input, Queue next, int count) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= count) return;
    int v = input.ids[ix], r = g.eq[v / 2];
    auto dist = Reverse ? a.to : a.from;
    int d = dist[v] + 1;
    for (int p = g.ptr[r]; p < g.ptr[r + 1]; p++) {
        if ((v & 1) != (int(g.val[p] > 0.) ^ int(Reverse))) continue;
        int2 b = g.ends[g.idx[p]];
        int w = a.node(abs(b.x) == r + 1 ? b.y : b.x);
        if (w < 0) continue;
        w ^= int(Reverse);
        if (!Reverse) {
            int z = a.owner[v];
            int prev = atomicCAS(a.owner + w, none, z);
            if (prev != none && prev != z) a.bad(12);
        }
        if (atomicCAS(dist + w, none, d) == none) push(next, w);
    }
}

// Ignore an unused signed incidence only if neither choice of direction
// is on a source-to-ground walk. A second admissible direction is ambiguous.
__global__ void orient(Graph g, Raw a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.ng) return;
    int j = g.centers[i], n = 0, best = INT_MAX, lead = none;
    int id[4];
    for (int z = 0; z < g.cnt[j]; z++) {
        int e = g.group[j].leaf[z];
        int2 edge = g.ends[e];
        int x = a.node(edge.x), y = a.node(edge.y), u = none;
        if (x >= 0 && a.from[x ^ 1] >= 0 && (y < 0 || a.to[y] >= 0)) u = x ^ 1;
        if (y >= 0 && a.from[y ^ 1] >= 0 && a.to[x] >= 0) {
            if (u >= 0) {
                a.bad(13);
                return;
            }
            u = y ^ 1;
        }
        a.leaf[e] = u;
        if (u < 0) continue;
        if (a.to[u] < 0) {
            a.bad(14);
            return;
        }
        int k = a.owner[u];
        for (int d = 0; d < n; d++)
            if (id[d] == k) {
                a.bad(15);
                return;
            }
        id[n++] = k;
        if (k < best) {
            best = k;
            lead = e;
        }
    }
    a.leader[j] = lead;
    a.copies[j] = n;
    if (!n) return;
    if (g.ends[j].y) {
        a.bad(16);
        return;
    }
    for (int k = 0; k < n; k++)
        atomicMin(a.rep + id[k], best);
    atomicAdd(&a.info->retained, n);
    atomicAdd(&a.info->groups, 1);
}

__device__ inline int head(Graph g, Raw a, int e) {
    int2 b = g.ends[e];
    int u = a.leaf[e];
    int x = a.node(b.x);
    return (x ^ 1) == u ? a.node(b.y) : x;
}

__device__ inline void bind(Raw a, int *image, int u, int v) {
    if (u < 0 || v < 0) {
        if (u != v) a.bad(17);
        return;
    }
    int seen = atomicCAS(image + u, none, v);
    if ((seen >= 0 && seen != v) || a.from[u] != a.from[v] || a.to[u] != a.to[v]) a.bad(18);
}

__global__ void check_classes(Graph g, Raw a, int *image, int *multi) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.ng) return;
    int j = g.centers[i], e = a.leader[j];
    if (e < 0) return;
    int u = a.leaf[e], v = head(g, a, e), root = a.owner[u];
    int q = atomicCAS(multi + root, 0, a.copies[j]);
    if (q && q != a.copies[j]) a.bad(19);
    for (int k = 0; k < g.cnt[j]; k++) {
        int f = g.group[j].leaf[k];
        int h = a.leaf[f];
        if (h < 0) continue;
        if (a.rep[a.owner[h]] != root) a.bad(20);
        bind(a, image, h, u);
        bind(a, image, head(g, a, f), v);
    }
}

__global__ void state_sizes(Graph g, Raw a, const int *image, int *ptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * a.n) return;
    ptr[i] = 0;
    bool unit = (i & 1) && g.al[g.eq[i / 2]] == 1.;
    if (unit) {
        if (a.from[i ^ 1] >= 0 || a.to[i] < 1 || a.to[i] + budget >= depth_limit ||
            image[i] != 2 * a.rep[i / 2] + 1) {
            a.bad(21);
            return;
        }
        if (a.rep[i / 2] == i / 2) {
            atomicAdd(&a.info->classes, 1);
            atomicAdd(&a.info->base, a.to[i]);
        }
    }
    if (!a.active(i)) return;
    if (a.active(i ^ 1) || image[i] < 0) {
        a.bad(22);
        return;
    }
    int owner = a.owner[i];
    if (owner != a.rep[owner]) return;
    if (image[i] != i) {
        a.bad(23);
        return;
    }
    int D = a.to[2 * owner + 1], start = a.from[i], stop = D + budget - a.to[i];
    if (D < 1 || D + budget >= depth_limit) {
        a.bad(24);
        return;
    }
    if (start > stop) return;
    if (start + a.to[i] < D) {
        a.bad(25);
        return;
    }
    ptr[i] = stop - start + 1;
    for (int d = start; d <= stop; d++)
        atomicAdd(a.info->layer + d, 1);
}

struct Transition {
    int next, gate, extra, center;
};

struct Table {
    int n, m;
    int *time, *nodes, *offset, *layer, *starts;
    Transition *arcs;
};

__global__ void offset_layers(Raw a, int *layer, int *cursor) {
    int k = 0;
    for (int d = 0; d <= depth_limit; d++) {
        layer[d] = cursor[d] = k;
        int n = a.info->layer[d];
        if (n) a.info->depth = d + 1;
        a.info->width = max(a.info->width, n);
        k += n;
    }
    a.info->states = k;
}

__global__ void number_states(Raw a, const int *ptr, int *idx, int *cursor, Table t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * a.n) return;
    for (int e = ptr[i]; e < ptr[i + 1]; e++) {
        int d = a.from[i] + e - ptr[i];
        int k = atomicAdd(cursor + d, 1);
        idx[e] = k;
        t.nodes[k] = i;
        t.time[k] = d;
    }
}

template <bool Write> __global__ void transitions(Graph g, Raw a, const int *ptr, const int *idx, Table t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.n) return;
    int u = t.nodes[i], r = g.eq[u / 2], d = t.time[i], q = 0;
    int D = a.to[2 * a.owner[u] + 1];
    for (int p = g.ptr[r]; p < g.ptr[r + 1]; p++) {
        int e = g.idx[p];
        if (a.leaf[e] != u) continue;
        int j = a.center[e];
        if (a.leader[j] != e) {
            a.bad(26);
            return;
        }
        int v = head(g, a, e), rv = v < 0 ? 0 : a.to[v], h = 1 + rv - a.to[u];
        if (h < 0) {
            a.bad(27);
            return;
        }
        if (d + 1 + rv > D + budget) continue;
        if (Write) {
            int w = none;
            if (v >= 0) {
                int k = ptr[v] + (d + 1 - a.from[v]);
                if (k < ptr[v] || k >= ptr[v + 1]) {
                    a.bad(28);
                    return;
                }
                w = idx[k];
                if (w <= i || w >= t.n || t.time[w] != d + 1) {
                    a.bad(29);
                    return;
                }
            }
            int cap = g.ends[j].x;
            int gate = cap > 0 ? a.cap_id[cap - 1] : a.nc;
            if (gate < 0 || gate > a.nc) {
                a.bad(30);
                return;
            }
            t.arcs[t.offset[i] + q] = {w, gate, h, j};
        }
        q++;
    }
    if (q == 0) a.bad(31);
    if (!Write) t.offset[i] = q;
}

struct Network {
    Raw a{};
    Table t{};
    Stats h{};
    Buffer<int> eq_id, cap_id, center, owner, from, to, rep, leaf, leader, copies;
    Buffer<int> time, nodes, offset, layer;
    Buffer<Transition> arcs;
    Buffer<Stats> info;

    static void scan(int *p, int n) {
        size_t size = 0;
        checked(cub::DeviceScan::ExclusiveSum(nullptr, size, p, p, n));
        Buffer<unsigned char> scratch(size);
        checked(cub::DeviceScan::ExclusiveSum(scratch.p, size, p, p, n));
    }

    template <bool Reverse> bool bfs(Graph g, Queue x, Queue y) {
        for (int i = 0; i < depth_limit; i++) {
            int count = 0;
            checked(cudaMemcpy(&count, x.length, sizeof(int), cudaMemcpyDeviceToHost));
            if (!count) return true;
            if (count > 2 * a.n) return false;
            checked(cudaMemsetAsync(y.length, 0, sizeof(int)));
            extend<Reverse><<<blocks(count), nt>>>(g, a, x, y, count);
            checked(cudaGetLastError());
            std::swap(x, y);
        }
        return false;
    }

    bool refresh() {
        checked(cudaGetLastError());
        h = info.get();
        return !h.bad;
    }

    bool init(const Prepared &p) {
        Graph g = p.g;
        int n = p.h.equalities, nc = p.h.capacities;
        if (!n || !nc || n > 8000000 || g.n > 30000000 || nc > 65536 || p.h.groups == 0) return false;
        eq_id.allocate(g.m);
        cap_id.allocate(g.m);
        center.allocate(g.n);
        owner.allocate(2 * n);
        from.allocate(2 * n);
        to.allocate(2 * n);
        rep.allocate(n);
        leaf.allocate(g.n);
        leader.allocate(g.n);
        copies.allocate(g.n);
        info.allocate(1);
        info.fill_all();
        from.fill_all(255);
        to.fill_all(255);
        owner.fill_all(255);
        a = {n,      p.h.groups, nc,    eq_id.p, cap_id.p, center.p, owner.p,
             from.p, to.p,       rep.p, leaf.p,  leader.p, copies.p, info.p};
        indexing<<<blocks(std::max({n, nc, a.ng})), nt>>>(g, a);
        if (!refresh()) return false;
        {
            Buffer<int> qa(2 * n), qb(2 * n), qc(2 * n), len(3);
            len.fill_all();
            Queue x{qa.p, len.p}, y{qb.p, len.p + 1}, z{qc.p, len.p + 2};
            seed<<<blocks(n), nt>>>(g, a, x, y);
            checked(cudaGetLastError());
            if (!bfs<false>(g, x, z) || !bfs<true>(g, y, z) || !refresh() || !h.units || h.units > 100000)
                return false;
        }
        orient<<<blocks(a.ng), nt>>>(g, a);
        if (!refresh() || !h.groups) return false;
        Buffer<int> ptr(2 * n + 1), cursor(depth_limit + 1);
        ptr.fill_all();
        {
            Buffer<int> multi(n), map(2 * n);
            multi.fill_all();
            map.fill_all(255);
            check_classes<<<blocks(a.ng), nt>>>(g, a, map.p, multi.p);
            if (!refresh()) return false;
            state_sizes<<<blocks(2 * n), nt>>>(g, a, map.p, ptr.p);
            if (!refresh()) return false;
        }
        layer.allocate(depth_limit + 1);
        offset_layers<<<1, 1>>>(a, layer.p, cursor.p);
        if (!refresh() || h.classes <= 0 || h.states <= 0 || h.states > 5000000 ||
            h.layer[0] != h.classes || h.depth <= 0 || h.depth > depth_limit)
            return false;
        scan(ptr.p, 2 * n + 1);
        Buffer<int> index(h.states);
        time.allocate(h.states);
        nodes.allocate(h.states);
        offset.allocate(h.states + 1);
        offset.fill_all();
        t = {h.states, 0, time.p, nodes.p, offset.p, layer.p, nullptr, nullptr};
        number_states<<<blocks(2 * n), nt>>>(a, ptr.p, index.p, cursor.p, t);
        checked(cudaGetLastError());
        transitions<false><<<blocks(t.n), nt>>>(g, a, ptr.p, index.p, t);
        if (!refresh()) return false;
        scan(offset.p, h.states + 1);
        checked(cudaMemcpy(&t.m, offset.p + t.n, sizeof(int), cudaMemcpyDeviceToHost));
        if (t.m <= 0 || t.m > 20000000) return false;
        arcs.allocate(t.m);
        t.arcs = arcs.p;
        transitions<true><<<blocks(t.n), nt>>>(g, a, ptr.p, index.p, t);
        return refresh();
    }
};
} // namespace walks
} // namespace ihpr_star
