#pragma once
#include "../common/device.cuh"
#include <cmath>

// Recognize a bounded linear fit with piecewise linear convex losses.
// The signs, coefficients, ownership and dimensions come from the raw
// matrix. Every typed variable is checked before dereferencing its links.
namespace ihpr_hinge {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::nt;
using ihpr_device::checked;

constexpr int pieces = 4, slopes = 2 * pieces - 1;

struct Report {
    int bad, obs, k, finite, terms;
};

struct Node {
    // Store links plus one so that all unassigned entries are zero.
    int wide, degree, copy, minus, plus, reverse, source, scaled, equation;
    int leaves, leaf[pieces], row[pieces], index;
    double rate;
};

struct Observation {
    int pivot, row, count;
    int leaf[pieces], constraint[pieces];
    double cut[pieces], cost[pieces];
};

struct Predictor {
    int col, copy;
    double upper;
};

struct Layout {
    int n, m;
    const int *p, *j;
    const double *a, *c, *l, *u, *b, *h;
    Node *v;
    Report *s;
    // These views become valid after incidence and size checks.
    Observation *obs = nullptr;
    Predictor *pred = nullptr;
    double *D = nullptr, *base = nullptr, *x = nullptr, *y = nullptr, *z = nullptr;

    __device__ void fail(int k) const { atomicCAS(&s->bad, 0, k); }

    __device__ bool open(int q) const { return gfree(q) && isinf(u[q]) && u[q] > 0.; }

    __device__ bool gfree(int q) const { return isinf(l[q]) && l[q] < 0.; }

    __device__ bool nonnegative(int q) const { return l[q] == 0. && u[q] > 0.; }

    __device__ bool unbounded(int q) const { return nonnegative(q) && isinf(u[q]); }

    __device__ bool unique(int &slot, int value) const {
        if (atomicCAS(&slot, 0, value + 1) != 0) {
            fail(20);
            return false;
        }
        return true;
    }
};

__global__ void incidence(Layout g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int a = g.p[i], b = g.p[i + 1];
    if (b - a != 2 && (b - a < 3 || b - a > 2048 || g.b[i] != g.h[i] || !isfinite(g.b[i]))) {
        g.fail(1);
        return;
    }
    if (b - a > 2) atomicAdd(&g.s->obs, 1);
    for (int p = a; p < b; p++) {
        Node &v = g.v[g.j[p]];
        atomicAdd(&v.degree, 1);
        if (b - a > 2) atomicAdd(&v.wide, 1);
    }
}

__global__ void local(Layout g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int a = g.p[i], b = a + 1;
    if (g.p[i + 1] != b + 1) return;
    int j = g.j[a], k = g.j[b];
    if (j == k) {
        g.fail(2);
        return;
    }
    if (g.v[j].wide || g.v[k].wide) {
        // A signed residual or predictor and its magnitude / box copy.
        if (g.v[k].wide) {
            int t = j;
            j = k;
            k = t;
            t = a;
            a = b;
            b = t;
        }
        if (g.v[k].wide || !g.open(j) || !g.nonnegative(k) || g.c[k] != 0. || g.b[i] != 0. ||
            !(g.h[i] > 0.) || !isinf(g.h[i]) || fabs(g.a[a]) != 1. || fabs(g.a[b]) != 1.) {
            g.fail(3);
            return;
        }
        Node &v = g.v[j];
        int old = atomicCAS(&v.copy, 0, k + 1);
        if (old != 0 && old != k + 1) {
            g.fail(4);
            return;
        }
        old = atomicCAS(&g.v[k].source, 0, j + 1);
        if (old != 0 && old != j + 1) {
            g.fail(5);
            return;
        }
        if (g.a[b] == 1.)
            g.unique(g.a[a] == 1. ? v.plus : v.minus, i);
        else if (g.a[a] == 1.)
            g.unique(v.reverse, i);
        else
            g.fail(6);
        return;
    }
    if (g.a[a] < 0.) {
        int t = j;
        j = k;
        k = t;
        t = a;
        a = b;
        b = t;
    }
    if (!(g.a[a] > 0.) || !isfinite(g.a[a]) || g.a[b] != -1. || !g.unbounded(j) || !g.unbounded(k) ||
        g.c[k] != 0.) {
        g.fail(7);
        return;
    }
    if (g.c[j] == 0. && g.h[i] == 0. && g.b[i] == 0.) {
        if (!g.unique(g.v[j].scaled, k) || !g.unique(g.v[k].equation, i)) return;
        g.v[j].rate = g.a[a];
    } else if (g.c[j] > 0. && isfinite(g.c[j]) && g.a[a] == 1. && g.b[i] <= 0. && isfinite(g.b[i]) &&
               g.h[i] > 0. && isinf(g.h[i]) && g.v[j].degree == 1) {
        int t = atomicAdd(&g.v[k].leaves, 1);
        if (t >= pieces) {
            g.fail(8);
            return;
        }
        g.v[k].leaf[t] = j;
        g.v[k].row[t] = i;
    } else
        g.fail(9);
}

__global__ void identify(Layout g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    Node &v = g.v[j];
    if (!v.wide) return;
    if (g.c[j] != 0.) {
        g.fail(10);
        return;
    }
    if (v.copy) {
        Node &a = g.v[v.copy - 1];
        if (a.degree != 3 || !v.plus || !v.minus || v.degree != v.wide + 2 + (v.reverse != 0)) {
            g.fail(11);
            return;
        }
        if (!v.reverse) {
            if (v.wide != 1 || !a.scaled) {
                g.fail(12);
                return;
            }
            Node &r = g.v[a.scaled - 1];
            if (!r.equation || r.leaves < 1 || r.leaves > pieces || r.degree != 1 + r.leaves) g.fail(13);
            return;
        }
        if (a.scaled) {
            g.fail(14);
            return;
        }
    } else if (v.degree != v.wide || !g.nonnegative(j)) {
        g.fail(15);
        return;
    }
    int k = atomicAdd(&g.s->k, 1), c = v.copy ? v.copy - 1 : j;
    v.index = k + 1;
    if (isfinite(g.u[c])) atomicAdd(&g.s->finite, 1);
}

__global__ void vars(Layout g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    Node &v = g.v[j];
    if (v.index) {
        int c = v.copy ? v.copy - 1 : j;
        g.pred[v.index - 1] = {j, c, g.u[c]};
    }
}

__global__ void gather(Layout g, int k, int m, int *next) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || g.p[i + 1] - g.p[i] == 2) return;
    int pivot = -1;
    for (int p = g.p[i]; p < g.p[i + 1]; ++p) {
        int j = g.j[p];
        if (!g.v[j].index) {
            if (pivot >= 0 || g.a[p] != 1.) {
                g.fail(16);
                return;
            }
            pivot = j;
        }
    }
    if (pivot < 0) {
        g.fail(17);
        return;
    }
    int t = atomicAdd(next, 1);
    if (t >= m) {
        g.fail(18);
        return;
    }
    Node &v = g.v[pivot];
    Node &a = g.v[v.copy - 1];
    Node &s = g.v[a.scaled - 1];
    Observation o{};
    o.row = i;
    o.pivot = pivot;
    o.count = s.leaves;
    for (int l = 0; l < s.leaves; ++l) {
        double w = g.c[s.leaf[l]], b = -g.b[s.row[l]];
        int h = l;
        for (; h > 0 && b < o.cut[h - 1]; --h) {
            o.cut[h] = o.cut[h - 1];
            o.cost[h] = o.cost[h - 1];
            o.leaf[h] = o.leaf[h - 1];
            o.constraint[h] = o.constraint[h - 1];
        }
        o.cut[h] = b;
        o.cost[h] = w;
        o.leaf[h] = s.leaf[l];
        o.constraint[h] = s.row[l];
    }
    if (o.cut[0] != 0.) {
        g.fail(19);
        return;
    }
    for (int p = g.p[i]; p < g.p[i + 1]; ++p) {
        int j = g.j[p];
        if (j != pivot) g.D[t * k + g.v[j].index - 1] += a.rate * g.a[p];
    }
    g.base[t] = a.rate * g.b[i];
    g.obs[t] = o;
    atomicAdd(&g.s->terms, 2 * o.count - 1);
}
} // namespace ihpr_hinge
