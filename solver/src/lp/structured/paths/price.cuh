// Pricing for separable unit flows with a small set of resource rows.
// The input arrays are borrowed. Every eligibility test reads device data.
#pragma once
#include "../common/device.cuh"
#include <cooperative_groups.h>
#include <cub/device/device_scan.cuh>
#include <cmath>
#include <math_constants.h>
#include <stdexcept>

namespace ihpr_path {
constexpr int block = 256;
constexpr int team = 32;
constexpr int max_links = 4;
constexpr int max_groups = 32;
constexpr int max_depth = 4096;
constexpr int max_controls = 768;

inline int blocks(int n) {
    return (n + block - 1) / block;
}

using ihpr_device::checked;
using ihpr_device::Buffer;

struct Count {
    int bad, src, sink, supply, demand, vertices, resources, aux, depth, width, top;
    int initial[max_groups], last[max_groups];
    double arc_scale, aux_scale;
};

struct Resource {
    int row, sign;
    double scale, rhs;
};

struct Links {
    int size;
    int id[max_links];
    double a[max_links];
};

struct Graph {
    int m, n;
    sparseMatrix M;
    const double *b, *h, *lo, *hi, *c;
    int *link_id, *tail, *head, *remain, *order, *level, *label, *side, *map;
    Resource *spec;
    Links *links;
    Count *count;
};

struct State {
    double *distance;
    double *weight;
};

inline bool plausible(const LP_info_cpu *a) {
    return a && a->A && a->m > 0 && a->m < 300000 && a->n >= 2LL * a->m && a->n <= 4000000 &&
           a->A->numElements >= a->n && a->A->numElements <= 8LL * a->n;
}

__device__ inline void fail(Graph g, int code) {
    atomicCAS(&g.count->bad, 0, code);
}

__device__ inline void maximum(double *p, double x) {
    atomicMax(reinterpret_cast<unsigned long long *>(p),
              static_cast<unsigned long long>(__double_as_longlong(x)));
}

__global__ void classify(Graph g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == g.m) g.link_id[i] = 0;
    if (i >= g.m) return;
    double l = g.b[i], h = g.h[i];
    bool eq = l == h;
    g.link_id[i] = eq ? 0 : 1;
    if (!eq) {
        if (!((isfinite(l) && isinf(h) && h > 0.) || (isfinite(h) && isinf(l) && l < 0.))) fail(g, 1);
        atomicAdd(&g.count->resources, 1);
        return;
    }
    atomicAdd(&g.count->vertices, 1);
    if (!isfinite(l) || fabs(l) > max_groups || l != trunc(l)) {
        fail(g, 2);
        return;
    }
    const bool src = l > 0., sink = l < 0.;
    if (src) {
        if (atomicCAS(&g.count->src, 0, i + 1)) {
            fail(g, 3);
            return;
        }
        atomicAdd(&g.count->supply, int(l));
    }
    if (sink) {
        if (atomicCAS(&g.count->sink, 0, i + 1)) {
            fail(g, 4);
            return;
        }
        atomicAdd(&g.count->demand, int(-l));
    }
    int start = g.M.rowPtr[i], end = g.M.rowPtr[i + 1], num = 0;
    if ((src || sink) && end - start != int(fabs(l))) {
        fail(g, 5);
        return;
    }
    for (int p = start; p < end; p++) {
        int j = g.M.colIndex[p];
        double v = g.M.value[p];
        if ((v != 1. && v != -1.) || (src && v != 1.) || (sink && v != -1.)) {
            fail(g, 6);
            continue;
        }
        if (atomicCAS((v > 0. ? g.tail : g.head) + j, -1, i) != -1) fail(g, 7);
        num += v > 0.;
        if (src) g.count->initial[p - start] = j;
        if (sink) g.count->last[p - start] = j;
    }
    if ((!sink && !num) || (!src && num == end - start)) fail(g, 8);
    g.remain[i] = num;
}

__global__ void columns(Graph g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j == g.n) g.map[j] = 0;
    double peak = (j < g.n && g.tail[j] >= 0) ? fabs(g.c[j]) : 0.;
    for (int d = 16; d; d >>= 1)
        peak = fmax(peak, __shfl_down_sync(0xffffffff, peak, d));
    if (!(j & 31)) maximum(&g.count->arc_scale, peak);
    if (j >= g.n) return;
    int t = g.tail[j], h = g.head[j];
    bool arc = t >= 0;
    g.map[j] = !arc;
    g.links[j].size = 0;
    if (arc != (h >= 0) || (arc && (h == t || g.hi[j] != 1.)) || g.lo[j] != 0. || !isfinite(g.hi[j]) ||
        g.hi[j] <= 0. || !isfinite(g.c[j])) {
        fail(g, 9);
        return;
    }
    if (!arc) {
        atomicAdd(&g.count->aux, 1);
        maximum(&g.count->aux_scale, fabs(g.c[j] * g.hi[j]));
    }
}

__global__ void sides(Graph g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < g.n && g.tail[j] < 0) g.side[g.map[j]] = j;
}

__global__ void resources(Graph g, double *D) {
    int i = blockIdx.x;
    if (i >= g.m || g.b[i] == g.h[i]) return;
    int k = g.link_id[i];
    const int sign = isfinite(g.h[i]) ? 1 : -1;
    double b = sign > 0 ? g.h[i] : -g.b[i];
    __shared__ double scale;
    if (!threadIdx.x) scale = fmax(fabs(b), 1.);
    __syncthreads();
    int start = g.M.rowPtr[i], end = g.M.rowPtr[i + 1];
    double peak = 0.;
    for (int p = start + threadIdx.x; p < end; p += block) {
        if (!isfinite(g.M.value[p])) fail(g, 10);
        peak = fmax(peak, fabs(g.M.value[p]));
    }
    for (int d = 16; d; d >>= 1)
        peak = fmax(peak, __shfl_down_sync(0xffffffff, peak, d));
    if (!(threadIdx.x & 31)) maximum(&scale, peak);
    __syncthreads();
    if (!threadIdx.x) g.spec[k] = {i, sign, scale, b / scale};
    for (int p = start + threadIdx.x; p < end; p += block) {
        int j = g.M.colIndex[p];
        double a = (double(sign) * g.M.value[p]) / scale;
        if (g.tail[j] < 0) {
            atomicAdd(D + k + g.count->resources * g.map[j], a * g.hi[j]);
        } else {
            Links &z = g.links[j];
            int q = atomicAdd(&z.size, 1);
            if (q >= max_links) {
                fail(g, 11);
                continue;
            }
            z.id[q] = k;
            z.a[q] = a;
        }
    }
}

// Reverse Kahn traversal from the sink. Each nonterminal vertex must
// reach exactly one terminal arc and every equality node must be visited.
__global__ void layers(Graph g) {
    auto grid = cooperative_groups::this_grid();
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;
    const int step = blockDim.x * gridDim.x;
    Count &z = *g.count;
    int src = z.src - 1, sink = z.sink - 1;
    if (!tid) {
        g.order[0] = sink;
        g.level[0] = 0;
        g.level[1] = 1;
        z.top = 1;
        z.depth = 1;
        z.width = 1;
    }
    grid.sync();
    for (int depth = 1; depth <= max_depth; depth++) {
        int left = g.level[depth - 1], right = g.level[depth];
        if (left == right) break;
        for (int q = left + (tid >> 5); q < right; q += step >> 5) {
            int h = g.order[q];
            int start = g.M.rowPtr[h];
            for (int p = start + (tid & 31); p < g.M.rowPtr[h + 1]; p += 32) {
                if (g.M.value[p] > 0.) continue;
                int j = g.M.colIndex[p], t = g.tail[j];
                int tag = h == sink ? p - start + 1 : g.label[h];
                if (t != src) {
                    int old = atomicCAS(g.label + t, 0, tag);
                    if ((old && old != tag) || tag <= 0) fail(g, 12);
                }
                if (atomicSub(g.remain + t, 1) == 1) {
                    int ix = atomicAdd(&z.top, 1);
                    g.order[ix] = t;
                }
            }
        }
        grid.sync();
        if (!tid) {
            g.level[depth + 1] = z.top;
            if (z.top > right) z.depth = depth + 1;
            z.width = max(z.width, z.top - right);
        }
        grid.sync();
    }
    if (!tid) {
        if (z.top != z.vertices || g.order[z.top - 1] != src) fail(g, 13);
        unsigned mask = 0;
        for (int k = 0; k < z.supply; k++) {
            int j = z.initial[k], h = g.head[j], id = 0;
            if (h == sink) {
                for (int a = 0; a < z.supply; a++)
                    if (z.last[a] == j) id = a + 1;
            } else
                id = g.label[h];
            if (id <= 0 || id > z.supply || (mask & (1u << (id - 1)))) {
                fail(g, 14);
                break;
            }
            mask |= 1u << (id - 1);
        }
    }
}

__global__ void sort_links(int n, Links *links) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= n) return;
    auto &c = links[j];
    for (int a = 1; a < c.size; a++) {
        int id = c.id[a];
        double v = c.a[a];
        int p = a;
        for (; p && c.id[p - 1] > id; --p) {
            c.id[p] = c.id[p - 1];
            c.a[p] = c.a[p - 1];
        }
        c.id[p] = id;
        c.a[p] = v;
    }
}

__global__ void reprice(Graph g, State s, const double *prices) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= g.n) return;
    const auto &e = g.links[j];
    double a = g.c[j];
    for (int k = 0; k < e.size; k++)
        a += prices[e.id[k]] * e.a[k];
    s.weight[j] = a;
}

__device__ inline void better(double &v, int &arg, double w, int k) {
    if (w < v || (w == v && k < arg)) {
        v = w;
        arg = k;
    }
}

__global__ void price(Graph g, State s, int depth) {
    auto grid = cooperative_groups::this_grid();
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;
    const int lane = tid & 31;
    if (!tid) {
        int sink = g.count->sink - 1;
        s.distance[sink] = 0.;
    }
    for (int d = 1; d < depth; d++) {
        grid.sync();
        int left = g.level[d], right = g.level[d + 1];
        for (int q = left + (tid >> 5); q < right; q += step >> 5) {
            int i = g.order[q];
            int best = 0x7fffffff;
            double value = CUDART_INF;
            for (int p = g.M.rowPtr[i] + lane; p < g.M.rowPtr[i + 1]; p += 32) {
                int j = g.M.colIndex[p];
                if (g.tail[j] == i) better(value, best, s.weight[j] + s.distance[g.head[j]], j);
            }
            for (int delta = 16; delta > 0; delta >>= 1) {
                double candidate = __shfl_down_sync(0xffffffff, value, delta);
                int ix = __shfl_down_sync(0xffffffff, best, delta);
                better(value, best, candidate, ix);
            }
            if (!lane) {
                bool ok = best < g.n && isfinite(value);
                if (!ok) fail(g, 15);
                s.distance[i] = value;
            }
        }
    }
}

struct Workspace {
    Graph g{};
    State s{};
    Count h{};
    Buffer<Count> header;
    Buffer<int> caps, tail, head, remain, order, start, labels, side, map;
    Buffer<Resource> spec;
    Buffer<Links> links;
    Buffer<double> D, dist, cost;
    int coop_blocks = team;

    bool init(const LP_info_gpu &a) {
        int m = a.m, n = a.n;
        if (!a.A || !a.A->rowPtr || !a.A->colIndex || !a.A->value || m <= 0 || n <= 0 ||
            a.A->numElements >= 0x7fffffff)
            return false;
        int co = 0, dev = -1, sm = 0;
        checked(cudaGetDevice(&dev));
        checked(cudaDeviceGetAttribute(&co, cudaDevAttrCooperativeLaunch, dev));
        checked(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev));
        if (!co || sm < team) return false;
        header.allocate(1);
        header.fill(1);
        caps.allocate(m + 1);
        tail.allocate(n);
        head.allocate(n);
        tail.fill(n, -1);
        head.fill(n, -1);
        remain.allocate(m);
        order.allocate(m);
        start.allocate(max_depth + 2);
        labels.allocate(m);
        labels.fill(m);
        map.allocate(n + 1);
        g = {m,      n,        *a.A,    a.AL,    a.AU,     a.l,     a.u,   a.c,     caps.p,  tail.p,
             head.p, remain.p, order.p, start.p, labels.p, nullptr, map.p, nullptr, nullptr, header.p};
        classify<<<blocks(m + 1), block>>>(g);
        checked(cudaGetLastError());
        h = header.get();
        if (h.bad || !h.supply || h.supply != h.demand || h.supply > max_groups || !h.resources ||
            h.resources > max_controls || h.vertices + h.resources != m)
            return false;
        links.allocate(n);
        g.links = links.p;
        columns<<<blocks(n + 1), block>>>(g);
        checked(cudaGetLastError());
        h = header.get();
        if (h.bad || h.aux + h.resources + h.supply > max_controls || !std::isfinite(h.arc_scale) ||
            !std::isfinite(h.aux_scale))
            return false;
        side.allocate(std::max(1, h.aux));
        spec.allocate(h.resources);
        size_t len = size_t(std::max(h.aux, 1)) * h.resources;
        D.allocate(len);
        D.fill(len);
        g.side = side.p;
        g.spec = spec.p;
        size_t w = 0, z = 0;
        checked(cub::DeviceScan::ExclusiveSum(nullptr, w, caps.p, caps.p, m + 1));
        checked(cub::DeviceScan::ExclusiveSum(nullptr, z, map.p, map.p, n + 1));
        Buffer<unsigned char> temp(std::max(w, z));
        checked(cub::DeviceScan::ExclusiveSum(temp.p, w, caps.p, caps.p, m + 1));
        checked(cub::DeviceScan::ExclusiveSum(temp.p, z, map.p, map.p, n + 1));
        sides<<<blocks(n), block>>>(g);
        checked(cudaGetLastError());
        resources<<<m, block>>>(g, D.p);
        checked(cudaGetLastError());
        h = header.get();
        if (h.bad) return false;
        sort_links<<<blocks(n), block>>>(n, links.p);
        checked(cudaGetLastError());
        void *args[] = {&g};
        checked(cudaLaunchCooperativeKernel((void *)layers, team, 128, args));
        h = header.get();
        if (h.bad || h.depth < 2 || h.depth > max_depth + 1) return false;
        dist.allocate(m);
        cost.allocate(n);
        s = {dist.p, cost.p};
        coop_blocks = std::min(team, (h.width + 3) / 4);
        return true;
    }

    void recover_distances(const double *prices) {
        reprice<<<blocks(g.n), block>>>(g, s, prices);
        checked(cudaGetLastError());
        void *args[] = {&g, &s, &h.depth};
        checked(cudaLaunchCooperativeKernel((void *)price, coop_blocks, 128, args));
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_path
