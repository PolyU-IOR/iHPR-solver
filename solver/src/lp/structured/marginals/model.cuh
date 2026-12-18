#pragma once
#include "../common/device.cuh"
#include "../../presolve/row_sparsify_device.h"
#include <chrono>

// Homogeneous marginal identities. An antipodal column pair codes the
// signed difference h, with cost w |h|. One definition per parent
// suffices if the resulting point satisfies every original identity.
namespace ihpr_marginal {
using ihpr_device::Buffer;
using ihpr_device::checked;
using ihpr_device::nt;
using ihpr_device::blocks;
constexpr int width = 32;
constexpr int max_dim = width * 32;
constexpr int max_depth = 18;

struct Report {
    int bad = 0, k = 0, groups = 0, done = 0, depth = 0, entries = 0;
    unsigned long long products = 0;
};

struct Aggregate {
    double w, lo, hi;
    int lower, upper, begin, end;
};

struct Matrix {
    int n, m;
    const int *p, *j;
    const double *a, *b, *h, *l, *u, *c;
    int *def, *level, *leaf, *hash, *group, *head, *next;
    unsigned *mask;
    Aggregate *sets;
    int *row, *col;
    Report *s;

    __device__ void fail(int id) const { atomicCAS(&s->bad, 0, id); }

    __host__ __device__ int count() const { return 2 * n + 1; }

    __device__ unsigned *bits(int j) const { return mask + size_t(j) * width; }

    __device__ bool same(int i, int j) const {
        for (int a = 0; a < width; ++a)
            if (bits(i)[a] != bits(j)[a]) return false;
        return true;
    }
};

__global__ void inspect(Matrix g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int start = g.p[i], end = g.p[i + 1];
    if (g.b[i] != 0. || g.h[i] != 0. || (end - start) % 2 || end - start > 24 || end - start < 4) {
        g.fail(1);
        return;
    }
    int parent = -1, terms = 0;
    for (int k = start; k < end; k++) {
        int j = g.j[k];
        if (j >= g.n) continue;
        if (g.a[k] == -1. && parent < 0)
            parent = j;
        else if (g.a[k] != 1.) {
            g.fail(2);
            return;
        }
        bool found = false;
        for (int t = start; t < end; t++)
            if (g.j[t] == j + g.n && g.a[t] == -g.a[k]) found = true;
        if (!found) {
            g.fail(3);
            return;
        }
        terms++;
    }
    if (parent < 0 || 2 * terms != end - start) {
        g.fail(4);
        return;
    }
    atomicMin(g.def + parent, i);
}

__global__ void seeds(Matrix g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    int i = j + g.n;
    if (!(g.c[j] > 0.) || !isfinite(g.c[j]) || g.c[j] != g.c[i] || !isfinite(g.u[j]) || !isfinite(g.u[i]) ||
        g.l[i] != 0. || !(g.l[j] >= 0.) || g.u[j] < g.l[j] || g.u[i] < 0. ||
        ((g.u[i] == 0.) != (g.l[j] > 0.))) {
        g.fail(5);
        return;
    }
    if (g.def[j] < g.m) {
        g.level[j] = -1;
        return;
    }
    int k = atomicAdd(&g.s->k, 1);
    if (k >= max_dim) {
        g.fail(6);
        return;
    }
    g.leaf[j] = k;
    g.level[j] = 0;
    g.bits(j)[k >> 5] = 1u << (k & 31);
    atomicAdd(&g.s->done, 1);
}

// A level reads only completed masks at strictly earlier levels. Load
// labels atomically because other vertices may be marked in this pass.
__global__ void propagate(Matrix g, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || atomicAdd(g.level + j, 0) >= 0) return;
    int i = g.def[j];
    if (i >= g.m) return;
    int depth = 0;
    for (int k = g.p[i]; k < g.p[i + 1]; ++k) {
        int h = g.j[k];
        if (h >= g.n || h == j) continue;
        int tag = atomicAdd(g.level + h, 0);
        if (tag < 0 || tag >= d) return;
        depth = max(depth, tag + 1);
    }
    if (depth != d) {
        g.fail(7);
        return;
    }
    for (int k = g.p[i]; k < g.p[i + 1]; ++k) {
        int h = g.j[k];
        if (h >= g.n || h == j) continue;
        for (int r = 0; r < width; r++) {
            unsigned t = g.bits(h)[r];
            if (g.bits(j)[r] & t) {
                g.fail(8);
                return;
            }
            g.bits(j)[r] |= t;
        }
    }
    atomicExch(g.level + j, d);
    atomicAdd(&g.s->done, 1);
    atomicMax(&g.s->depth, d);
}

__global__ void partition(Matrix g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    unsigned h = 0x9747b28cu;
    for (int r = 0; r < width; r++) {
        unsigned v = g.bits(j)[r] * 0x9e3779b1u;
        h ^= v ^ (v >> 15);
        h *= 16777619u;
    }
    h = (h ^ (h >> 16)) % g.count();
    for (int t = 0; t < 128; t++) {
        int s = atomicCAS(g.hash + h, -1, j);
        if (s == -1 || g.same(j, s)) {
            g.next[j] = atomicExch(g.head + (s == -1 ? j : s), j);
            return;
        }
        if (++h == g.count()) h = 0;
    }
    g.fail(9);
}

__global__ void group_rows(Matrix g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.head[j] < 0) return;
    int r = atomicAdd(&g.s->groups, 1);
    Aggregate t{0., -INFINITY, INFINITY, -1, -1, 0, 0};
    for (int k = g.head[j]; k >= 0; k = g.next[k]) {
        g.group[k] = r;
        t.w += g.c[k];
        double l = g.l[k] - g.u[k + g.n], u = g.u[k];
        if (l > t.lo || (l == t.lo && k < t.lower)) {
            t.lo = l;
            t.lower = k;
        }
        if (u < t.hi || (u == t.hi && k < t.upper)) {
            t.hi = u;
            t.upper = k;
        }
    }
    if (!(t.lo < t.hi) || !isfinite(t.w)) {
        g.fail(10);
        return;
    }
    int nr = 0;
    for (int b = 0; b < width; b++)
        nr += __popc(g.bits(j)[b]);
    if (!nr) {
        g.fail(11);
        return;
    }
    t.begin = atomicAdd(&g.s->entries, nr);
    t.end = t.begin + nr;
    atomicAdd(&g.s->products, (unsigned long long)nr * nr);
    g.sets[r] = t;
}

__global__ void compress(Matrix g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.head[j] < 0) return;
    int r = g.group[j], p = g.sets[r].begin;
    for (int i = 0; i < width; i++) {
        unsigned bits = g.bits(j)[i];
        for (; bits; bits &= bits - 1) {
            g.row[p] = r;
            g.col[p++] = 32 * i + __ffs(bits) - 1;
        }
    }
}

inline bool plausible(const LP_info_gpu &a) {
    return a.n >= 4096 && !(a.n & 1) && a.n <= 2400000 && a.m >= a.n && a.m <= 5000000 && a.A &&
           a.A->rowPtr;
}

struct Basis {
    Buffer<Report> state;
    Buffer<int> def, level, leaf, hash, group, head, next, row, col;
    Buffer<unsigned> mask;
    Buffer<Aggregate> sets;

    bool reduce(const LP_info_gpu &a, Matrix &g, Report &s) {
        int n = a.n / 2, m = a.m;
        size_t avail = 0, total = 0;
        checked(cudaMemGetInfo(&avail, &total));
        if (360ULL * n + 48ULL * m + (size_t(1) << 30) > avail) return false;
        state.allocate(1);
        state.fill(1);
        def.allocate(n);
        def.fill(n, 0x7f);
        g = {n,       m,       a.A->rowPtr, a.A->colIndex, a.A->value, a.AL,    a.AU,    a.l,
             a.u,     a.c,     def.p,       nullptr,       nullptr,    nullptr, nullptr, nullptr,
             nullptr, nullptr, nullptr,     nullptr,       nullptr,    state.p};
        inspect<<<blocks(m), nt>>>(g);
        if ((s = state.get()).bad) return false;
        level.allocate(n);
        leaf.allocate(n);
        mask.allocate(size_t(width) * n);
        mask.fill(size_t(width) * n);
        g.level = level.p;
        g.leaf = leaf.p;
        g.mask = mask.p;
        seeds<<<blocks(n), nt>>>(g);
        s = state.get();
        if (s.bad || s.k < 2 || s.k > max_dim) return false;
        for (int d = 1; d <= max_depth; d++) {
            propagate<<<blocks(n), nt>>>(g, d);
            if ((d % 5) == 0) {
                s = state.get();
                if (s.bad) return false;
                if (s.done == n) break;
            }
        }
        s = state.get();
        if (s.bad || s.done != n) return false;
        hash.allocate(g.count());
        hash.fill(g.count(), -1);
        group.allocate(n);
        head.allocate(n);
        head.fill(n, -1);
        next.allocate(n);
        g.hash = hash.p;
        g.group = group.p;
        g.head = head.p;
        g.next = next.p;
        partition<<<blocks(n), nt>>>(g);
        if ((s = state.get()).bad) return false;
        sets.allocate(n);
        g.sets = sets.p;
        group_rows<<<blocks(n), nt>>>(g);
        s = state.get();
        if (s.bad || s.entries <= 0 || s.entries > 2000000 || s.groups > 200000 || s.products > 24000000ULL)
            return false;
        row.allocate(s.entries);
        col.allocate(s.entries);
        g.row = row.p;
        g.col = col.p;
        compress<<<blocks(n), nt>>>(g);
        checked(cudaGetLastError());
        return true;
    }
};
} // namespace ihpr_marginal
