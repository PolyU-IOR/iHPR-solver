#pragma once
// Recover directed, possibly different terminals behind common paid edges.
// Only vertex identifications proven injective inside each commodity survive.
#include "../shared_walks/walks.cuh"
#include "ordering.cuh"

namespace ihpr_star::branching {
using walks::Raw;
using walks::Queue;

struct Info {
    int bad, demands, classes, vertices, arcs, leaves, dim[5];
};

struct Meta {
    int count, low, high, ground;
};

struct PairMap {
    Meta *demand;
    int *parent, *members, *joint, *dim, *bit, *source, *sinks, *node, *seen;
    Info *info;

    __device__ void bad(int e) const { atomicMax(&info->bad, e); }
};

struct Edge {
    int u, v, mask, first, second, paid;
};

struct Node {
    int root, colors;
};

__device__ inline int leader(int *p, int i) {
    while (true) {
        int j = atomicAdd(p + i, 0);
        if (i == j) return i;
        i = j;
    }
}

__device__ inline void join(int *p, int i, int j) {
    for (;;) {
        i = leader(p, i);
        j = leader(p, j);
        if (i == j) return;
        int h = max(i, j);
        if (atomicCAS(p + h, h, min(i, j)) == h) return;
    }
}

__global__ void begin(Raw a, PairMap p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) {
        p.parent[i] = p.members[i] = i;
        p.demand[i] = {0, INT_MAX, -1, 0};
    }
    if (i < 2 * a.n) p.joint[i] = i;
}

__global__ void components(Graph g, Raw a, PairMap p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.cost[j] != 0.) return;
    int2 e = g.ends[j];
    if (e.y) join(p.parent, a.node(e.x) / 2, a.node(e.y) / 2);
}

__global__ void identify(Graph g, Raw a, PairMap p) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < a.n) {
        int i = g.eq[j];
        if (g.al[i] == 1.) {
            auto q = p.demand + leader(p.parent, j);
            atomicAdd(&q->count, 1);
            atomicMin(&q->low, i);
            atomicMax(&q->high, i);
        }
    }
    if (j < g.n && !g.cost[j]) {
        int2 e = g.ends[j];
        if (e.x && !e.y) atomicExch(&p.demand[leader(p.parent, a.node(e.x) / 2)].ground, 1);
    }
}

__global__ void seed_pairs(Raw a, PairMap p, Queue x, Queue y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    auto d = p.demand[i];
    if (!d.count) return;
    if (d.ground || d.count != 2 || d.low >= d.high) {
        p.bad(1);
        return;
    }
    int u = 2 * a.eq_id[d.low] + 1, v = 2 * a.eq_id[d.high];
    a.from[u] = 0;
    a.to[v] = 0;
    a.owner[u] = i;
    walks::push(x, u);
    walks::push(y, v);
    atomicAdd(&p.info->demands, 1);
}

__global__ void directed(Graph g, Raw a, PairMap p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.ng) return;
    int j = g.centers[i], m = 0, rep = -1, seen[4];
    for (int k = 0; k < g.cnt[j]; k++) {
        int l = g.group[j].leaf[k];
        int2 edge = g.ends[l];
        int x = a.node(edge.x), y = a.node(edge.y);
        a.leaf[l] = -1;
        if (x < 0 || y < 0) continue;
        int u = -1, v = -1;
        if (a.active(x ^ 1) && a.active(y)) {
            u = x ^ 1;
            v = y;
        }
        if (a.active(y ^ 1) && a.active(x)) {
            if (u >= 0) {
                p.bad(2);
                return;
            }
            u = y ^ 1;
            v = x;
        }
        if (u < 0) continue;
        if (a.owner[u] < 0 || a.owner[u] != a.owner[v] || a.active(u ^ 1) || a.active(v ^ 1)) {
            p.bad(3);
            return;
        }
        int c = a.owner[u];
        a.leaf[l] = u;
        for (int h = 0; h < m; h++)
            if (seen[h] == c) {
                p.bad(4);
                return;
            }
        seen[m++] = c;
        if (rep < 0)
            rep = l;
        else {
            int2 old = g.ends[rep];
            int A = a.node(old.x), B = a.node(old.y);
            int u0 = a.active(A ^ 1) && a.active(B) ? (A ^ 1) : (B ^ 1);
            int v0 = u0 == (A ^ 1) ? B : A;
            join(p.members, c, a.owner[u0]);
            join(p.joint, u, u0);
            join(p.joint, v, v0);
        }
    }
    a.leader[j] = rep;
    a.copies[j] = m;
    if (m) {
        atomicAdd(&p.info->arcs, 1);
        atomicAdd(&p.info->leaves, m);
    }
}

__global__ void commodities(Raw a, PairMap p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n || !p.demand[i].count) return;
    int root = leader(p.members, i);
    int k = atomicAdd(p.dim + root, 1);
    if (k >= 4) {
        p.bad(5);
        return;
    }
    int u = 2 * a.eq_id[p.demand[i].low] + 1, v = 2 * a.eq_id[p.demand[i].high];
    if (!a.active(u) || !a.active(v) || a.active(u ^ 1) || a.active(v ^ 1)) {
        p.bad(6);
        return;
    }
    int s = leader(p.joint, u);
    int prev = atomicCAS(p.source + root, -1, s);
    if (prev != -1 && prev != s) {
        p.bad(7);
        return;
    }
    p.sinks[4 * root + k] = i;
}

// The bit positions define the order of the subset recurrence. Each
// validated class contains at most four distinct components.
__global__ void order_commodities(Raw a, PairMap p) {
    int root = blockIdx.x * blockDim.x + threadIdx.x;
    if (root >= a.n || !p.dim[root]) return;
    int n = p.dim[root], ids[4];
    for (int k = 0; k < n; ++k)
        ids[k] = p.sinks[4 * root + k];
    for (int k = 0; k < n; ++k) {
        int i = ids[k], rank = 0;
        for (int j = 0; j < n; ++j)
            rank += ids[j] < i;
        int v = 2 * a.eq_id[p.demand[i].high];
        p.sinks[4 * root + rank] = leader(p.joint, v);
        p.bit[i] = 1 << rank;
    }
}

__global__ void count_vertices(Raw a, PairMap p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n && p.dim[i] > 0) {
        atomicAdd(&p.info->dim[p.dim[i]], 1);
        atomicAdd(&p.info->classes, 1);
    }
    if (i >= 2 * a.n || !a.active(i)) return;
    int root = leader(p.joint, i);
    int c = a.owner[i];
    if (c < 0 || a.owner[root] < 0 || a.active(i ^ 1) ||
        leader(p.members, c) != leader(p.members, a.owner[root])) {
        p.bad(8);
        return;
    }
    int bit = p.bit[c];
    if (!bit || (atomicOr(p.seen + root, bit) & bit)) {
        p.bad(9);
        return;
    }
    if (i == root) {
        p.node[root] = 1;
        atomicAdd(&p.info->vertices, 1);
    }
}

__global__ void vertices(Raw a, PairMap p, Node *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * a.n) return;
    if (!p.seen[i]) {
        p.node[i] = -1;
        return;
    }
    int root = leader(p.members, a.owner[i]);
    int w = p.node[i];
    out[w] = {root, p.seen[i]};
}

__global__ void materialize(Graph g, Raw a, PairMap p, Edge *edges, int *cursor, order::Key *keys,
                            int *ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.ng) return;
    int j = g.centers[i], l = a.leader[j];
    if (l < 0) return;
    int u = a.leaf[l], v = walks::head(g, a, l);
    int id = p.node[leader(p.joint, u)], jd = p.node[leader(p.joint, v)];
    int mask = 0;
    for (int k = 0; k < g.cnt[j]; k++) {
        int l0 = g.group[j].leaf[k], x = a.leaf[l0];
        if (x < 0) continue;
        int y = walks::head(g, a, l0);
        if (p.node[leader(p.joint, x)] != id || p.node[leader(p.joint, y)] != jd) {
            p.bad(10);
            return;
        }
        mask |= p.bit[a.owner[x]];
    }
    int2 z = g.ends[j];
    int f = z.x ? a.cap_id[z.x - 1] : -1, t = z.y ? a.cap_id[z.y - 1] : -1;
    int k = atomicAdd(cursor, 1);
    edges[k] = {id, jd, mask, f, t, j};
    keys[k] = order::pair(id, j);
    ids[k] = k;
}

struct Network : walks::Network {
    Buffer<Meta> demand;
    Buffer<int> parent, members, joint, dim, bit, source, sinks, node, seen;
    Buffer<Info> meta;
    Buffer<int> outgoing;
    Buffer<Node> nodes2;
    Buffer<Edge> edges2;
    PairMap p{};
    Info report{};
    Graph graph{};

    bool valid() {
        checked(cudaGetLastError());
        report = meta.get();
        return !report.bad && refresh();
    }

    bool init(Prepared &prep) {
        Graph g = graph = prep.g;
        int n = prep.h.equalities, nc = prep.h.capacities;
        if (!n || !nc || n > 5000000 || g.n > 30000000 || nc > 65536 || !prep.h.groups) return false;
        order::rows(g.eq, n);
        order::rows(g.cap, nc);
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
        a = {n,      prep.h.groups, nc,    eq_id.p, cap_id.p, center.p, owner.p,
             from.p, to.p,          rep.p, leaf.p,  leader.p, copies.p, info.p};
        walks::indexing<<<blocks(std::max({n, nc, a.ng})), nt>>>(g, a);
        if (!refresh()) return false;
        demand.allocate(n);
        parent.allocate(n);
        members.allocate(n);
        joint.allocate(2 * n);
        dim.allocate(n);
        dim.fill_all();
        bit.allocate(n);
        bit.fill_all();
        source.allocate(n);
        source.fill_all(255);
        sinks.allocate(4 * n);
        sinks.fill_all(255);
        node.allocate(2 * n);
        node.fill_all();
        seen.allocate(2 * n);
        seen.fill_all();
        meta.allocate(1);
        meta.fill_all();
        p = {demand.p, parent.p, members.p, joint.p, dim.p, bit.p,
             source.p, sinks.p,  node.p,    seen.p,  meta.p};
        begin<<<blocks(2 * n), nt>>>(a, p);
        components<<<blocks(g.n), nt>>>(g, a, p);
        identify<<<blocks(std::max(g.n, n)), nt>>>(g, a, p);
        {
            Buffer<int> qa(2 * n), qb(2 * n), qc(2 * n), len(3);
            len.fill_all();
            Queue x{qa.p, len.p}, y{qb.p, len.p + 1}, z{qc.p, len.p + 2};
            seed_pairs<<<blocks(n), nt>>>(a, p, x, y);
            if (!valid() || !report.demands || report.demands > 16384) return false;
            if (!bfs<false>(g, x, z) || !bfs<true>(g, y, z) || !valid()) return false;
        }
        directed<<<blocks(a.ng), nt>>>(g, a, p);
        if (!valid() || !report.arcs) return false;
        commodities<<<blocks(n), nt>>>(a, p);
        if (!valid()) return false;
        order_commodities<<<blocks(n), nt>>>(a, p);
        count_vertices<<<blocks(2 * n), nt>>>(a, p);
        if (!valid() || !report.vertices) return false;
        scan(node.p, 2 * n);
        nodes2.allocate(report.vertices);
        edges2.allocate(report.arcs);
        Buffer<int> cursor(1);
        cursor.fill_all();
        vertices<<<blocks(2 * n), nt>>>(a, p, nodes2.p);
        Buffer<order::Key> keys(report.arcs);
        Buffer<int> ids(report.arcs);
        materialize<<<blocks(a.ng), nt>>>(g, a, p, edges2.p, cursor.p, keys.p, ids.p);
        if (!valid() || cursor.get() != report.arcs) return false;
        // Reuse one outgoing adjacency, sorted by source then original paid
        // column, across all corridor widths. Reverse distances use integers.
        outgoing.allocate(report.arcs);
        order::permutation(keys.p, ids.p, outgoing.p, report.arcs);
        return true;
    }
};
} // namespace ihpr_star::branching
