// Entropy regularization in the space of paths, without enumerating paths.
// Entropy and derivatives on the network. Resource prices use the raw row order.
#pragma once
#include "price.cuh"
#include <cublas_v2.h>
#include <cstdint>

namespace ihpr_path {
namespace thermal {
// Pack arcs once per resident LP. Outgoing packets are in head-dependent
// traversal order, incoming packets reference the exact same arc IDs.
struct Packet {
    int head, id;
    double w;
};

struct Child {
    int first, count;
};

struct LinkMoment {
    int child;
    double mass;
};

struct Layer {
    double *v, *entropy, *normal, *flow, *press, *occupy, *slope;
    double *D, *K, *C;
    int r;
    Packet *edges;
    int *reverse, *root;
    double *gauge;
    int *split, *offset;
    Child *active;
    LinkMoment *weights;
    int ld;
};

__global__ void packets(Graph g, Layer a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || g.b[i] != g.h[i]) return;
    int l = g.M.rowPtr[i], u = g.M.rowPtr[i + 1], q = l, t = u;
    for (int k = l; k < u; k++) {
        int id = g.M.colIndex[k];
        if (g.tail[id] == i) {
            a.edges[q] = Packet{g.head[id], id, 0.};
            a.offset[id] = q++;
        } else {
            a.edges[--t] = Packet{g.tail[id], id, 0.};
            a.reverse[id] = t;
        }
    }
    if (q != t) fail(g, 51);
    a.split[i] = q;
}

__global__ void stage_prices(Graph g, State s, Layer a, const double *prices) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.n || g.tail[id] < 0) return;
    double w = g.c[id];
    const Links &c = g.links[id];
    for (int k = 0; k < c.size; k++)
        w += prices[c.id[k]] * c.a[k];
    // Center path energies by the previous hard suffix distances.
    double reduced = g.tail[id] == g.count->src - 1 ? 0. : w + (a.gauge[g.head[id]] - a.gauge[g.tail[id]]);
    a.edges[a.offset[id]].w = reduced;
    a.edges[a.reverse[id]].w = reduced;
    s.weight[id] = w;
}

__device__ inline double sum32(double z) {
    for (int d = 16; d; d >>= 1)
        z += __shfl_down_sync(0xffffffff, z, d);
    return __shfl_sync(0xffffffff, z, 0);
}

__device__ inline double min32(double z) {
    for (int d = 16; d; d >>= 1)
        z = fmin(z, __shfl_down_sync(0xffffffff, z, d));
    return __shfl_sync(0xffffffff, z, 0);
}

// An independent forward prefix and backward suffix partition for each
// forced source arc. The component check in layers() guarantees a unique
// entry and exit. Remove the entry cost from the conditional distribution.
__global__ void roots(Graph g, Layer a) {
    int k = threadIdx.x;
    if (k >= g.count->supply) return;
    int j = g.head[g.count->initial[k]];
    if (j == g.count->sink - 1) return;
    int tag = g.label[j] - 1;
    if (tag < 0 || tag >= g.count->supply) {
        fail(g, 53);
        return;
    }
    a.root[tag] = j;
}

template <bool Prefix, bool Gradient>
__device__ void sweep_vertex(Graph g, State s, Layer a, int u, double T) {
    const int lane = threadIdx.x & 31;
    int start = Prefix ? a.split[u] : g.M.rowPtr[u];
    int end = Prefix ? g.M.rowPtr[u + 1] : a.split[u];
    int p0 = start + lane;
    auto V = Prefix ? a.normal : a.v;
    auto H = Prefix ? a.slope : a.entropy;
    double best = CUDART_INF, hard = CUDART_INF;
    double E[4], D[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        if (p0 + 32 * k < end) {
            Packet z = a.edges[p0 + 32 * k];
            E[k] = z.w + V[z.head];
            best = fmin(best, E[k]);
            if (Gradient) D[k] = H[z.head];
            if (!Prefix) hard = fmin(hard, z.w + s.distance[z.head]);
        }
    for (int p = p0 + 128; p < end; p += 32) {
        Packet z = a.edges[p];
        best = fmin(best, z.w + V[z.head]);
        if (!Prefix) hard = fmin(hard, z.w + s.distance[z.head]);
    }
    best = min32(best);
    if (!Prefix) hard = min32(hard);
    double sum = 0., ent = 0.;
#pragma unroll
    for (int k = 0; k < 4; k++)
        if (p0 + 32 * k < end) {
            double q = (best - E[k]) / T;
            double prob = q > -735. ? exp(q) : 0.;
            sum += prob;
            if (Gradient && prob > 0.) ent += prob * (q + D[k]);
        }
    for (int p = p0 + 128; p < end; p += 32) {
        Packet z = a.edges[p];
        double q = (best - (z.w + V[z.head])) / T;
        double prob = q > -735. ? exp(q) : 0.;
        sum += prob;
        if (Gradient && prob > 0.) ent += prob * (q + H[z.head]);
    }
    sum = sum32(sum);
    if (Gradient) ent = sum32(ent);
    if (!lane) {
        if (!(sum >= 1.) || !isfinite(best) || (!Prefix && !isfinite(hard))) fail(g, 31);
        double l = log(sum);
        V[u] = best - T * l;
        if (Gradient) H[u] = ent / sum - l;
        if (!Prefix) s.distance[u] = hard;
    }
}

template <bool Gradient> __global__ void partition(Graph g, State s, Layer a, int depth, double T) {
    auto grid = cooperative_groups::this_grid();
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warps = (blockDim.x * gridDim.x) >> 6;
    int lane = tid >> 5, src = g.count->src - 1, sink = g.count->sink - 1;
    if (!tid) {
        s.distance[sink] = a.v[sink] = a.entropy[sink] = 0.;
        a.normal[src] = a.slope[src] = 0.;
    }
    for (int d = 1; d < depth - 1; d++) {
        grid.sync();
        if (lane < warps) {
            for (int q = g.level[d] + lane; q < g.level[d + 1]; q += warps)
                sweep_vertex<false, Gradient>(g, s, a, g.order[q], T);
        } else {
            int t = depth - 1 - d;
            for (int q = g.level[t] + lane - warps; q < g.level[t + 1]; q += warps)
                sweep_vertex<true, Gradient>(g, s, a, g.order[q], T);
        }
    }
}

// A Boltzmann path visits an arc iff it has a prefix ending at its tail,
// that arc, and a suffix from its head. Compute the log probability first.
template <bool Gradient> __global__ void marginals(Graph g, Layer a, double T) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int src = g.count->src - 1, sink = g.count->sink - 1;
    if (e < g.m && g.b[e] == g.h[e]) {
        if (e == src || e == sink)
            a.occupy[e] = e == src ? 0. : double(g.count->supply);
        else {
            int k = a.root[g.label[e] - 1];
            double t = (a.v[k] - a.normal[e] - a.v[e]) / T;
            a.occupy[e] = t > -735. ? exp(fmin(0., t)) : 0.;
        }
    }
    if (e >= g.n || g.tail[e] < 0) return;
    int i = g.tail[e], j = g.head[e];
    if (i == src) {
        a.flow[e] = 1.;
        a.press[e] = 0.;
        return;
    }
    int k = a.root[g.label[i] - 1];
    double q = ((a.v[k] - a.normal[i]) - (a.edges[a.offset[e]].w + a.v[j])) / T;
    double z = q > -735. ? exp(fmin(0., q)) : 0.;
    if (!isfinite(q) || q > 1.e-4) fail(g, 32);
    a.flow[e] = z;
    a.press[e] = Gradient && z > 0. ? z * (a.entropy[k] - a.slope[i] - a.entropy[j] - q) : 0.;
}

__global__ void unshift(Graph g, State s, Layer a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || g.b[i] != g.h[i] || i == g.count->src - 1) return;
    a.v[i] += a.gauge[i];
    s.distance[i] += a.gauge[i];
    a.gauge[i] = s.distance[i];
}

constexpr double cutoff = 1.e-25;

__global__ void collect(Graph g, Layer a) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= g.n) return;
    int i = g.tail[e];
    if (i < 0 || i == g.count->src - 1) return;
    double x = a.flow[e];
    if (x <= cutoff) return;
    const auto &m = g.links[e];
    int j = g.head[e], r = a.r;
    for (int k = 0; k < m.size; ++k) {
        int row = m.id[k];
        double u = x * m.a[k];
        atomicAdd(a.D + i * a.ld + row, u);
        atomicAdd(a.K + j * a.ld + row, u);
        for (int l = 0; l < m.size; ++l) {
            int col = m.id[l];
            if (col <= row) atomicAdd(a.C + col * r + row, u * m.a[l]);
        }
    }
}

// D_i gives the vector of conditional mean resources consumed after arriving at i.
// K_i collects the expected resources on arcs entering i. Matrix layout is
// column-major with one column per vertex. Cutoff applies only to derivatives.
// Exclude negligible transition masses only when constructing the Hessian.
// Reduce the scan length once per vertex rather than once per feature.
__global__ void compact_weights(Graph g, Layer a) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x, q = tid >> 5;
    if (q >= g.count->vertices) return;
    int i = g.order[q], first = g.M.rowPtr[i], end = a.split[i], lane = tid & 31;
    int n = 0;
    if (a.occupy[i] > cutoff) {
        for (int p = first; p < end; p += 32) {
            int id = p + lane;
            Packet e;
            double flow = 0.;
            if (id < end) {
                e = a.edges[id];
                flow = a.flow[e.id];
            }
            unsigned mask = __ballot_sync(0xffffffff, flow > cutoff);
            if (flow > cutoff) {
                int offset = __popc(mask & ((1u << lane) - 1u));
                a.weights[first + n + offset] = {e.head, flow};
            }
            n += __popc(mask);
        }
    }
    if (!lane) a.active[i] = {first, n};
}

// Partition both the feature coordinates and the outgoing alternatives.
// A feature tile has W consecutive destinations. Its Q independent
// accumulators are reduced within the same block, before the level barrier.
__global__ void conditional(Graph g, Layer a, int depth) {
    constexpr int W = 32, Q = 8;
    auto grid = cooperative_groups::this_grid();
    int r = a.r, tiles = (r + W - 1) / W;
    int lane = threadIdx.x % W, group = threadIdx.x / W;
    __shared__ double sums[W * Q];
    for (int lev = 1; lev < depth - 1; lev++) {
        int first = g.level[lev], work = (g.level[lev + 1] - first) * tiles;
        for (int q = blockIdx.x; q < work; q += gridDim.x) {
            int i = g.order[first + q / tiles], k = (q % tiles) * W + lane;
            double occ = a.occupy[i];
            if (occ <= cutoff) continue;
            Child y = a.active[i];
            double v = 0., u = 0.;
            if (k < r) {
                int p = y.first + group, end = y.first + y.count;
                for (; p + Q < end; p += 2 * Q) {
                    auto e = a.weights[p], f = a.weights[p + Q];
                    v += e.mass * a.D[e.child * a.ld + k];
                    u += f.mass * a.D[f.child * a.ld + k];
                }
                if (p < end) {
                    auto e = a.weights[p];
                    v += e.mass * a.D[e.child * a.ld + k];
                }
                if (!group) v += a.D[i * a.ld + k];
            }
            sums[threadIdx.x] = v + u;
            __syncthreads();
            if (!group && k < r) {
                double v = sums[lane];
#pragma unroll
                for (int z = 1; z < Q; z++)
                    v += sums[lane + z * W];
                a.D[i * a.ld + k] = v / occ;
            }
            __syncthreads();
        }
        grid.sync();
    }
}

__global__ void center(Graph g, Layer a) {
    int k = blockIdx.x * blockDim.x + threadIdx.x, r = a.r;
    if (k >= r * r) return;
    int i = k % r, j = k / r;
    if (j > i) return;
    double z = a.C[k];
    for (int id = 0; id < g.count->supply; id++) {
        int b = g.head[g.count->initial[id]] * a.ld;
        z -= a.D[b + i] * a.D[b + j];
    }
    a.C[k] = z;
}

// Sum the two cross moments from a single dense FP64 product. The
// packed physical dimensions are private to this GEMM and never used
// to index the active-set constraints.
__global__ void combine_gram(double *C, const double *P, int r, int ld, double f) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= r * r) return;
    int i = k % r, j = k / r;
    if (j <= i) C[k] = f * (C[k] + (P[i + j * ld] + P[j + i * ld]));
}

struct Moment {
    Buffer<double> gram;
    int ld = 0, pad = 0;
    Buffer<double> v, entropy, normal, flow, press, occupy, slope, D, K, C;
    Buffer<Packet> edges;
    Buffer<int> reverse, root;
    Buffer<double> gauge;
    Buffer<int> split, offset;
    Buffer<Child> active;
    Buffer<LinkMoment> weights;
    Layer a{};
    cublasHandle_t handle = nullptr;
    Moment() = default;
    Moment(const Moment &) = delete;
    Moment &operator=(const Moment &) = delete;

    ~Moment() {
        if (handle) cublasDestroy(handle);
    }

    static void blas(cublasStatus_t v) {
        if (v != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("moment linear algebra failed");
    }

    void prepare(const Workspace &w) {
        int m = w.g.m, n = w.g.n, r = w.h.resources;
        if (r < 1 || r > max_controls || m < 1 || m > 100000000)
            throw std::runtime_error("moment dimensions");
        ld = ((r + 15) / 16) * 16;
        pad = ((m + 7) / 8) * 8;
        if (static_cast<int64_t>(pad) * ld > 100000000) throw std::runtime_error("moment storage limit");
        v.allocate(m);
        entropy.allocate(m);
        normal.allocate(m);
        flow.allocate(n);
        press.allocate(n);
        occupy.allocate(m);
        slope.allocate(m);
        D.allocate(ld * pad);
        K.allocate(ld * pad);
        C.allocate(r * r);
        gram.allocate(ld * ld);
        int nnz = w.g.M.numElements;
        edges.allocate(nnz);
        reverse.allocate(n);
        root.allocate(max_groups);
        gauge.allocate(m);
        gauge.fill(m);
        split.allocate(m);
        offset.allocate(n);
        active.allocate(m);
        weights.allocate(nnz);
        a = {v.p, entropy.p, normal.p,  flow.p, press.p, occupy.p, slope.p,  D.p,      K.p,       C.p,
             r,   edges.p,   reverse.p, root.p, gauge.p, split.p,  offset.p, active.p, weights.p, ld};
        packets<<<blocks(m), block>>>(w.g, a);
        roots<<<1, max_groups>>>(w.g, a);
        checked(cudaGetLastError());
        blas(cublasCreate(&handle));
    }

    void sweep(Workspace &w, const double *p, double T, bool derivative = true) {
        if (!(T > 0.) || !std::isfinite(T)) throw std::runtime_error("invalid temperature");
        stage_prices<<<blocks(w.g.n), block>>>(w.g, w.s, a, p);
        checked(cudaGetLastError());
        void *args[] = {&w.g, &w.s, &a, &w.h.depth, &T};
        void *fn = derivative ? (void *)partition<true> : (void *)partition<false>;
        checked(cudaLaunchCooperativeKernel(fn, 2 * w.coop_blocks, 128, args));
        int count = blocks(std::max(w.g.m, w.g.n));
        if (derivative)
            marginals<true><<<count, block>>>(w.g, a, T);
        else
            marginals<false><<<count, block>>>(w.g, a, T);
        unshift<<<blocks(w.g.m), block>>>(w.g, w.s, a);
        checked(cudaGetLastError());
    }

    void hessian(Workspace &w, double T) {
        int r = w.h.resources;
        D.fill(ld * pad);
        K.fill(ld * pad);
        C.fill(r * r);
        collect<<<blocks(w.g.n), block>>>(w.g, a);
        compact_weights<<<blocks(w.h.vertices * 32), block>>>(w.g, a);
        checked(cudaGetLastError());
        void *args[] = {&w.g, &a, &w.h.depth};
        int device = 0, sm = 0, live = 0;
        checked(cudaGetDevice(&device));
        checked(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, device));
        checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&live, conditional, 256, 0));
        int work = std::max(1, w.h.width) * ((r + 31) / 32);
        int count = std::min(work, sm * std::min(live, 4));
        checked(cudaLaunchCooperativeKernel((void *)conditional, count, 256, args));
        center<<<blocks(r * r), block>>>(w.g, a);
        checked(cudaGetLastError());
        double factor = 1. / T;
        double one = 1., zero = 0.;
        blas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, ld, ld, pad, &one, D.p, ld, K.p, ld, &zero,
                         gram.p, ld));
        combine_gram<<<blocks(r * r), block>>>(C.p, gram.p, r, ld, factor);
        checked(cudaGetLastError());
    }
};
} // namespace thermal
} // namespace ihpr_path
