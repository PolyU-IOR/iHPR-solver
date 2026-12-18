#pragma once
#include "../common/device.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <climits>
#include <cstdint>
#include <cmath>

namespace ihpr_star {
template <class T> using Buffer = ihpr_device::Buffer<T, true>;
using ihpr_device::nt;
using ihpr_device::blocks;
using ihpr_device::checked;

struct Status {
    int error;
    int edges, groups, equalities, capacities;
    int n[5], cursor[5];
};

struct Star {
    int leaf[4];
};

struct Graph {
    int n, m;
    const int *ptr, *idx;
    const double *val, *cost, *lo, *hi, *al, *au;
    int2 *ends;
    Star *group;
    int *link, *cnt, *centers, *eq, *cap;
    Status *status;

    __device__ void reject(int code) const { atomicMax(&status->error, code); }
};

inline bool plausible(const LP_info_cpu *m) {
    if (!m || !m->A || !m->A->rowPtr || !m->m || !m->n || m->A->numElements >= INT_MAX ||
        m->n >= (1 << 28) || m->m >= (1 << 28))
        return false;
    const long long n = m->n, k = m->m, e = m->A->numElements;
    // Groups with 1..4 leaves. Each link consumes two entries, each
    // variable has at most two more, every retained row is nonempty.
    return m->obj_constant == 0. && 2 * k > n && 2 * e >= 2 * k + n && 5 * e <= 18 * n;
}

__device__ inline bool attach(int2 *end, int signed_row) {
    int first = atomicCAS(&end->x, 0, signed_row);
    if (!first) return true;
    if (abs(first) == abs(signed_row)) return false;
    return !atomicCAS(&end->y, 0, signed_row);
}

__global__ void inspect_rows(Graph g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    const int b = g.ptr[i], e = g.ptr[i + 1], k = e - b;
    if (k <= 0 || k > 2048) {
        g.reject(1);
        return;
    }
    if (g.al[i] == -INFINITY && g.au[i] == 0. && k == 2) {
        const int a = g.idx[b], v = g.idx[b + 1];
        if (a < 0 || a >= g.n || v < 0 || v >= g.n) {
            g.reject(2);
            return;
        }
        int z = g.val[b] < 0 ? a : v, f = g.val[b] < 0 ? v : a;
        if (g.cost[z] != 1. || g.cost[f] != 0. || fabs(g.val[b]) != 1. || g.val[b + 1] != -g.val[b] ||
            atomicCAS(g.link + f, -1, i) != -1) {
            g.reject(3);
            return;
        }
        int j = atomicAdd(g.cnt + z, 1);
        if (j >= 4) {
            g.reject(4);
            return;
        }
        g.group[z].leaf[j] = f;
        atomicAdd(&g.status->edges, 1);
        return;
    }
    bool eq = g.al[i] == g.au[i] && isfinite(g.al[i]) && k <= 32;
    if (!eq && !(g.al[i] == -INFINITY && isfinite(g.au[i]) && g.au[i] > 0.)) {
        g.reject(5);
        return;
    }
    for (int q = b; q < e; ++q) {
        int j = g.idx[q];
        double v = g.val[q];
        if (j < 0 || j >= g.n || g.cost[j] != (eq ? 0. : 1.) || !(eq ? fabs(v) == 1. : v == 1.) ||
            !attach(g.ends + j, v > 0 ? i + 1 : -(i + 1))) {
            g.reject(6);
            return;
        }
    }
    if (eq)
        g.eq[atomicAdd(&g.status->equalities, 1)] = i;
    else
        g.cap[atomicAdd(&g.status->capacities, 1)] = i;
}

__global__ void inspect_columns(Graph g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    if (g.lo[j] != 0. || g.hi[j] != 1.) {
        g.reject(7);
        return;
    }
    // Canonicalize endpoints. Assembly order must not affect arithmetic.
    int2 a = g.ends[j];
    if (abs(a.y) < abs(a.x) && a.y) g.ends[j] = make_int2(a.y, a.x);
    int k = g.cnt[j];
    if (g.cost[j] == 0.) {
        if (g.link[j] < 0 || k != 0) g.reject(8);
    } else {
        if (g.cost[j] != 1. || k < 1 || k > 4 || g.link[j] >= 0) {
            g.reject(9);
            return;
        }
        for (int i = 1; i < k; ++i)
            for (int q = i; q > 0 && g.group[j].leaf[q - 1] > g.group[j].leaf[q]; --q) {
                int tmp = g.group[j].leaf[q];
                g.group[j].leaf[q] = g.group[j].leaf[q - 1];
                g.group[j].leaf[q - 1] = tmp;
            }
        atomicAdd(g.status->n + k, 1);
        atomicAdd(&g.status->groups, 1);
    }
}

__global__ void list_centers(Graph g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = j < g.n ? g.cnt[j] : 0;
#pragma unroll
    for (int r = 1; r <= 4; ++r) {
        unsigned mask = __ballot_sync(0xffffffff, k == r);
        if (!mask) continue;
        int first = __ffs(mask) - 1, offset = 0;
        if ((threadIdx.x & 31) == first) offset = atomicAdd(g.status->cursor + r, __popc(mask));
        offset = __shfl_sync(0xffffffff, offset, first);
        if (k == r) g.centers[offset + __popc(mask & ((1u << (threadIdx.x & 31)) - 1))] = j;
    }
}

__device__ __forceinline__ double incidence(const double *y, int id) {
    return id > 0 ? y[id - 1] : (id < 0 ? -y[-id - 1] : 0.);
}

__device__ __forceinline__ double dot(const double *y, int2 a) {
    return incidence(y, a.x) + incidence(y, a.y);
}

struct Prepared {
    Buffer<Status> status;
    Buffer<int2> ends;
    Buffer<int> link, cnt, centers, eq, cap;
    Buffer<Star> group;
    Status h{};
    Graph g{};

    bool init(const LP_info_gpu &lp) {
        int n = lp.n, m = lp.m;
        if (!lp.A || !lp.A->rowPtr || m <= 0 || n <= 0 || m >= (1 << 28) || n >= (1 << 28)) return false;
        size_t free, total;
        checked(cudaMemGetInfo(&free, &total));
        if (180ULL * n + 144ULL * m + size_t(2) * 1024 * 1024 * 1024 > free) return false;
        status.allocate(1);
        status.fill_all();
        ends.allocate(n);
        ends.fill_all();
        link.allocate(n);
        link.fill_all(255);
        cnt.allocate(n);
        cnt.fill_all();
        eq.allocate(m);
        cap.allocate(m);
        group.allocate(n);
        centers.allocate(n);
        g = {n,     m,      lp.A->rowPtr, lp.A->colIndex, lp.A->value, lp.c,      lp.l, lp.u,  lp.AL,
             lp.AU, ends.p, group.p,      link.p,         cnt.p,       centers.p, eq.p, cap.p, status.p};
        inspect_rows<<<blocks(m), nt>>>(g);
        checked(cudaGetLastError());
        h = status.get();
        if (h.error || h.edges < 1 || h.equalities < 1) return false;
        inspect_columns<<<blocks(n), nt>>>(g);
        checked(cudaGetLastError());
        h = status.get();
        if (h.error || h.edges + h.groups != n || h.edges + h.equalities + h.capacities != m) return false;
        int begin[5] = {};
        for (int k = 1; k <= 4; k++) {
            begin[k] = h.cursor[k] = begin[k - 1] + h.n[k - 1];
        }
        checked(cudaMemcpy(status.p, &h, sizeof(h), cudaMemcpyHostToDevice));
        list_centers<<<blocks(n), nt>>>(g);
        checked(cudaGetLastError());
        h = status.get();
        for (int k = 1; k <= 4; k++)
            if (h.cursor[k] != begin[k] + h.n[k]) return false;
        return true;
    }
};

} // namespace ihpr_star
