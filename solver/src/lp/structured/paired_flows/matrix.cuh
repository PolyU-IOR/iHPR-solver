#pragma once
#include "corridor.cuh"
#include "../newton/sparse_newton.cuh"

namespace ihpr_star::branching::fractional {
// The reduced LP has unit positive price per used edge, conservation of
// each color, shared resource rows, then inequalities flow <= edge. A
// single-color edge is both its own flow and its own paid variable.
struct Index {
    int *node, *gate, *visit, *link, *center;
    int nv, ne, nc, eq, caps, leaves, m, n;

    __device__ int cap(int id) const { return id < 0 || gate[id + 1] == gate[id] ? -1 : eq + gate[id]; }

    __device__ int paid(int j) const { return center[j] == center[j + 1] ? visit[j] : leaves + center[j]; }
};

struct Data {
    Index p;
    sparseMatrix at, a;
    double *c, *b, *initial, *ref;
    int *bad;
};

using corridor::Scan;

__global__ void tag(Labels a, Dp x, Scan c, Index p, double near, const int *keep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.nc) p.gate[i] = int(c.use[i] >= near || x.price[i] > 1.e-7 || (keep && keep[i]));
    if (i >= p.ne) return;
    int mask = c.mask[i];
    if (!mask) return;
    auto e = a.edge[i];
    int d = __popc(mask);
    p.visit[i] = d;
    p.link[i] = d > 1 ? d : 0;
    p.center[i] = int(d > 1);
    for (int h = mask; h; h &= h - 1) {
        int k = __ffs(h) - 1;
        atomicExch(p.node + 4 * e.u + k, 1);
        atomicExch(p.node + 4 * e.v + k, 1);
    }
}

__global__ void rhs(PairMap g, Dp x, Data t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto p = t.p;
    if (i < p.nc) {
        int k = p.cap(i);
        if (k >= 0) {
            t.b[k] = 1.;
            t.ref[k] = -x.price[i];
        }
    }
    if (i < p.nv) {
        for (int k = 0; k < 4; k++) {
            int l = 4 * i + k, j = p.node[l];
            if (j != p.node[l + 1]) t.b[j] = 0.;
        }
    }
}

__global__ void demands(PairMap g, Data t, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size || !g.dim[i]) return;
    for (int k = 0; k < g.dim[i]; k++) {
        int u = 4 * g.node[g.source[i]] + k, v = 4 * g.node[g.sinks[4 * i + k]] + k;
        auto a = t.p.node;
        if (u == v || a[u] == a[u + 1] || a[v] == a[v + 1]) {
            atomicMax(t.bad, 2);
            return;
        }
        t.b[a[u]] = 1.;
        t.b[a[v]] = -1.;
    }
}

__device__ inline void emit(sparseMatrix at, int &pos, int row, double v) {
    at.colIndex[pos] = row;
    at.value[pos] = v;
    ++pos;
}

template <bool Write> __global__ void columns(Labels a, Scan c, Data t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto p = t.p;
    auto at = t.at;
    if (i >= p.ne || !c.mask[i]) return;
    auto e = a.edge[i];
    int s = c.mask[i], d = __popc(s);
    int u = p.cap(e.first), v = p.cap(e.second);
    int start = p.visit[i], k = 0;
    int row = p.eq + p.caps + p.link[i];
    double mx = 0.;
    for (int h = s; h; h &= h - 1, ++k) {
        int j = start + k, r = __ffs(h) - 1;
        if (!Write) {
            at.rowPtr[j] = 2 + (d > 1 ? 1 : int(u >= 0) + int(v >= 0));
            continue;
        }
        int pos = at.rowPtr[j];
        emit(at, pos, p.node[4 * e.u + r], 1.);
        emit(at, pos, p.node[4 * e.v + r], -1.);
        if (d > 1) emit(at, pos, row + k, 1.);
        double val = c.flow[4 * i + r];
        t.initial[j] = val;
        mx = fmax(mx, val);
    }
    int col = p.paid(i);
    if (!Write) {
        if (d > 1) at.rowPtr[col] = d + int(u >= 0) + int(v >= 0);
    } else {
        int pos = at.rowPtr[col];
        if (d == 1)
            pos += 2;
        else
            for (int l = 0; l < d; l++)
                emit(at, pos, row + l, -1.);
        if (u >= 0) emit(at, pos, u, 1.);
        if (v >= 0) emit(at, pos, v, 1.);
        if (pos != at.rowPtr[col + 1]) atomicMax(t.bad, 3);
        t.c[col] = 1.;
        t.initial[col] = mx;
    }
}

template <bool Write> __global__ void transpose(sparseMatrix a, sparseMatrix b, int *offset) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.row) return;
    for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++) {
        int j = a.colIndex[k];
        if (Write) {
            int p = b.rowPtr[j] + atomicAdd(offset + j, 1);
            b.colIndex[p] = i;
            b.value[p] = a.value[k];
        } else
            atomicAdd(b.rowPtr + j, 1);
    }
}

inline int scan(int *p, int n) {
    Network::scan(p, n + 1);
    int s;
    checked(cudaMemcpy(&s, p + n, sizeof(int), cudaMemcpyDeviceToHost));
    return s;
}

struct Matrix {
    Buffer<int> node, gate, visit, link, center, bad, ptr, row, ind, col;
    Buffer<double> cost, initial, b, ref, values, coefs;
    Data t{};

    bool build(const Network &g, const Bounds &a, const Distribution &x, const corridor::Corridor &c,
               double near = .79, const int *keep = nullptr) {
        auto &p = t.p;
        p.nv = g.report.vertices;
        p.ne = g.report.arcs;
        p.nc = g.a.nc;
        int e = p.ne, n = p.nv, m = p.nc;
        if (e <= 0 || n <= 0 || n > 9000000 || e > 22000000 || m <= 0) return false;
        bad.allocate(1);
        bad.fill_all();
        t.bad = bad.p;
        node.allocate(4 * n + 1);
        gate.allocate(m + 1);
        visit.allocate(e + 1);
        link.allocate(e + 1);
        center.allocate(e + 1);
        node.fill_all();
        gate.fill_all();
        visit.fill_all();
        link.fill_all();
        center.fill_all();
        p.node = node.p;
        p.gate = gate.p;
        p.visit = visit.p;
        p.link = link.p;
        p.center = center.p;
        tag<<<blocks(std::max(e, m)), nt>>>(a.a, x.x, c.c, p, near, keep);
        p.eq = scan(node.p, 4 * n);
        p.caps = scan(gate.p, m);
        p.leaves = scan(visit.p, e);
        p.n = p.leaves + scan(center.p, e);
        p.m = p.eq + p.caps + scan(link.p, e);
        if (p.n > 900000 || p.m > 900000 || !p.leaves || p.eq != c.h.nodes || p.leaves != c.h.pairs)
            return false;
        ptr.allocate(p.n + 1);
        ptr.fill_all();
        row.allocate(p.m + 1);
        row.fill_all();
        t.at.rowPtr = ptr.p;
        t.at.row = p.n;
        t.at.col = p.m;
        t.a.rowPtr = row.p;
        t.a.row = p.m;
        t.a.col = p.n;
        initial.allocate(p.n);
        cost.allocate(p.n);
        cost.fill_all();
        b.allocate(p.m);
        b.fill_all();
        ref.allocate(p.m);
        ref.fill_all();
        t.initial = initial.p;
        t.c = cost.p;
        t.b = b.p;
        t.ref = ref.p;
        rhs<<<blocks(std::max(n, m)), nt>>>(g.p, x.x, t);
        demands<<<blocks(g.a.n), nt>>>(g.p, t, g.a.n);
        columns<false><<<blocks(e), nt>>>(a.a, c.c, t);
        int nz = scan(ptr.p, p.n);
        if (nz < 2 * p.leaves || nz > 6 * p.n) return false;
        t.at.numElements = t.a.numElements = nz;
        ind.allocate(nz);
        values.allocate(nz);
        col.allocate(nz);
        coefs.allocate(nz);
        t.at.colIndex = ind.p;
        t.at.value = values.p;
        t.a.colIndex = col.p;
        t.a.value = coefs.p;
        columns<true><<<blocks(e), nt>>>(a.a, c.c, t);
        Buffer<int> offset(p.m);
        offset.fill_all();
        transpose<false><<<blocks(p.n), nt>>>(t.at, t.a, nullptr);
        if (scan(t.a.rowPtr, p.m) != nz) return false;
        transpose<true><<<blocks(p.n), nt>>>(t.at, t.a, offset.p);
        checked(cudaGetLastError());
        return !bad.get();
    }

    bool pattern(ihpr_newton::dss::Pattern &pat) {
        LP_info_gpu lp{};
        lp.m = t.p.m;
        lp.n = t.p.n;
        lp.A = &t.a;
        lp.AT = &t.at;
        return pat.build(lp);
    }
};
} // namespace ihpr_star::branching::fractional
