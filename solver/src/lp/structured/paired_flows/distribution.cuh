#pragma once
#include "bounds.cuh"
#include <math_constants.h>

namespace ihpr_star::branching {
constexpr int limit = 1024;

struct State {
    int id, used;
};

struct Option {
    int child, sibling, edge, extra;
};

struct Dag {
    int *layer, *index, *start, *root;
    State *row;
    Option *action;
    int *bad;
    // One slot per state and action position. The occasional long
    // choice list uses a CSR tail. The original edge index remains
    // available for the final visit-count restriction.
    int4 *slot;
    int stride;
    order::Incoming incoming;

    __device__ int at(int i, int start, int k) const {
        int h = k - start;
        return h < 8 ? i + h * stride : 8 * stride + k;
    }
};

__global__ void bucket(Labels a, Dag d, int n, int *cursor = nullptr, order::Key *keys = nullptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !a.slack[i]) return;
    int first = a.distance[i] + __popc(i & 15) - 1;
    for (int l = a.budget(i >> 4); l >= 0; --l) {
        if (!(a.slack[i] & (1 << l))) continue;
        int layer = first + a.budget(i >> 4) - l;
        if (!cursor) {
            atomicAdd(d.layer + layer, 1);
            continue;
        }
        int row = d.layer[layer] + atomicAdd(cursor + layer, 1);
        // width <= 24 and 16 * vertices < 2^26. A layer contains
        // at most one copy of a given (subset state, slack) pair.
        keys[row] = order::pair(layer, 32 * i + l);
    }
}

__global__ void number(Labels a, Dag d, const order::Key *keys, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int code = order::index(keys[row]), i = code / 32, l = code % 32;
    d.row[row] = {i, l};
    d.index[i * (a.width + 1) + l] = row;
}

__device__ inline int get_row(Labels a, Dag d, int id, int used) {
    if (used < 0 || used > a.budget(id >> 4) || !(a.slack[id] & (1 << used))) {
        atomicMax(d.bad, 1);
        return -1;
    }
    return d.index[id * (a.width + 1) + used];
}

__global__ void root_ids(PairMap p, Labels a, Dag d, int n, int *cursor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p.dim[i]) return;
    int k = atomicAdd(cursor, 1);
    int id = p.node[p.source[i]] * 16 + (1 << p.dim[i]) - 1;
    d.root[k] = get_row(a, d, id, 0);
}

template <bool Write> __global__ void expand(Labels a, Dag d, int n) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    int id = d.row[row].id, l = d.row[row].used;
    int v = id >> 4, s = id & 15, cost = a.distance[id], count = 0;
    if (cost) {
        for (int h = (s - 1) & s; h; h = (h - 1) & s)
            if (h < (s ^ h)) {
                int x = 16 * v + h, y = 16 * v + (s ^ h);
                int add = a.distance[x] + a.distance[y] - cost;
                if (add + l > a.budget(v)) continue;
                if (Write) {
                    int k = get_row(a, d, x, l + add), m = get_row(a, d, y, l + add);
                    if (k >= row || m >= row || k < 0 || m < 0) atomicMax(d.bad, 2);
                    d.action[d.start[row] + count] = {k, m, -1, add};
                }
                count++;
            }
        for (int j = a.out.offset[v]; j < a.out.offset[v + 1]; j++) {
            int edge = a.out.arc[j];
            auto e = a.edge[edge];
            if ((e.mask & s) != s) continue;
            int x = 16 * e.v + s, add = 1 + a.distance[x] - cost;
            if (add + l > a.budget(v)) continue;
            if (Write) {
                int k = get_row(a, d, x, l + add);
                if (k >= row || k < 0) atomicMax(d.bad, 3);
                d.action[d.start[row] + count] = {k, -1, edge, add};
            }
            count++;
        }
        if (!count) atomicMax(d.bad, 4);
    }
    if (!Write) d.start[row] = count;
}

__global__ void arrange(Dag d, const Edge *e, int n, order::Key *keys) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int p = d.start[i], end = d.start[i + 1];
    for (int k = p; k < end; ++k) {
        auto z = d.action[k];
        int a = -1, b = -1;
        if (z.edge >= 0) {
            auto edge = e[z.edge];
            a = edge.first;
            b = edge.second;
        }
        if (b >= (1 << 25) - 1 || z.extra < 0 || z.extra >= 32) {
            atomicMax(d.bad, 5);
            return;
        }
        d.incoming.record(keys, k, z.child, a >= 0 ? n + a : z.sibling, b >= 0 ? n + b : -1);
        d.slot[d.at(i, p, k)] = {z.child, z.sibling, a, 32 * (b + 1) + z.extra};
    }
}

struct Cost {
    __device__ inline static double get(int4 z, const double *price) {
        int b = (z.w >> 5) - 1;
        return double(z.w & 31) + ((z.z >= 0 ? price[z.z] : 0.) + (b >= 0 ? price[b] : 0.));
    }
};

struct Layout {
    Buffer<int> layer, index, start, root, bad, incoming, transition;
    Buffer<State> row;
    Buffer<Option> action;
    Buffer<int4> slot;
    Dag d{};
    int depth = 0, n = 0, ops = 0, first[limit + 2]{};

    bool init(const Network &g, const Bounds &b) {
        depth = b.h.depth + 3;
        n = b.h.states;
        ops = b.h.transitions;
        if (depth > limit || n > 40000000 || ops > 240000000) return false;
        int size = 16 * g.report.vertices;
        layer.allocate(depth + 2);
        layer.fill_all();
        index.allocate(size_t(size) * (b.a.width + 1));
        start.allocate(n + 1);
        start.fill_all();
        root.allocate(g.report.classes);
        if (8LL * n + ops > 48000000) return false;
        row.allocate(n);
        action.allocate(ops);
        slot.allocate(8 * n + ops);
        bad.allocate(1);
        bad.fill_all();
        incoming.allocate(n + g.a.nc + 1);
        incoming.fill_all();
        transition.allocate(3 * ops);
        d = {layer.p,  index.p, start.p, root.p, row.p,
             action.p, bad.p,   slot.p,  n,      {incoming.p, transition.p}};
        Buffer<int> cursor(depth + 3);
        cursor.fill_all();
        bucket<<<blocks(size), nt>>>(b.a, d, size);
        Network::scan(layer.p, depth + 2);
        checked(cudaMemcpy(first, layer.p, (depth + 2) * sizeof(int), cudaMemcpyDeviceToHost));
        if (first[depth + 1] != n) return false;
        {
            Buffer<order::Key> keys(n), sorted(n);
            bucket<<<blocks(size), nt>>>(b.a, d, size, cursor.p, keys.p);
            order::sort(keys.p, sorted.p, n);
            number<<<blocks(n), nt>>>(b.a, d, sorted.p, n);
        }
        root_ids<<<blocks(g.a.n), nt>>>(g.p, b.a, d, g.a.n, cursor.p + depth + 2);
        order::rows(root.p, g.report.classes);
        expand<false><<<blocks(n), nt>>>(b.a, d, n);
        Network::scan(start.p, n + 1);
        int nnz = 0;
        checked(cudaMemcpy(&nnz, start.p + n, sizeof(int), cudaMemcpyDeviceToHost));
        if (nnz != ops || bad.get()) return false;
        expand<true><<<blocks(n), nt>>>(b.a, d, n);
        if (bad.get()) return false;
        Buffer<order::Key> keys(3 * ops), sorted(3 * ops);
        arrange<<<blocks(n), nt>>>(d, g.edges2.p, n, keys.p);
        if (bad.get()) return false;
        Network::scan(incoming.p, n + g.a.nc + 1);
        order::sort(keys.p, sorted.p, 3 * ops);
        order::unpack<<<blocks(3 * ops), nt>>>(sorted.p, transition.p, 3 * ops);
        checked(cudaGetLastError());
        return !bad.get();
    }
};

struct Summary {
    double smooth, bound, traversals, extra, ends, violation, projected;
    int bad;
};

struct Dp {
    const Edge *edge;
    double *value, *opt, *prob, *mass, *price, *grad, *push;
    Summary *stat;
};

template <bool Hard> __global__ void minimize(Dag d, Dp x, int start, int count, double T) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    i += start;
    int p = d.start[i], end = d.start[i + 1];
    if (p == end) {
        x.value[i] = x.opt[i] = 0.;
        return;
    }
    double best = CUDART_INF, lo = CUDART_INF;
    if (end - p <= 8) {
        // Keep short choice lists in registers through both reductions.
        double r[8]{};
#pragma unroll
        for (int h = 0; h < 8; h++)
            if (p + h < end) {
                int4 z = d.slot[i + h * d.stride];
                double w = Cost::get(z, x.price);
                r[h] = w + x.value[z.x] + (z.y >= 0 ? x.value[z.y] : 0.);
                if (Hard) best = fmin(best, w + x.opt[z.x] + (z.y >= 0 ? x.opt[z.y] : 0.));
                lo = fmin(lo, r[h]);
            }
        double total = 0.;
#pragma unroll
        for (int h = 0; h < 8; h++)
            if (p + h < end) {
                double v = (lo - r[h]) / T;
                r[h] = v < -735. ? 0. : exp(v);
                total += r[h];
            }
#pragma unroll
        for (int h = 0; h < 8; h++)
            if (p + h < end) x.prob[i + h * d.stride] = r[h] / total;
        x.value[i] = lo - T * log(total);
        if (Hard) x.opt[i] = best;
        return;
    }
    for (int j = p; j < end; j++) {
        int4 z = d.slot[d.at(i, p, j)];
        double w = Cost::get(z, x.price);
        double r = w + x.value[z.x] + (z.y >= 0 ? x.value[z.y] : 0.);
        if (Hard) best = fmin(best, w + x.opt[z.x] + (z.y >= 0 ? x.opt[z.y] : 0.));
        lo = fmin(lo, r);
        x.prob[d.at(i, p, j)] = r;
    }
    double total = 0.;
    for (int j = p; j < end; j++) {
        double w = (lo - x.prob[d.at(i, p, j)]) / T;
        double f = w < -735. ? 0. : exp(w);
        total += f;
        x.prob[d.at(i, p, j)] = f;
    }
    for (int j = p; j < end; j++)
        x.prob[d.at(i, p, j)] /= total;
    x.value[i] = lo - T * log(total);
    if (Hard) x.opt[i] = best;
}

__global__ void initialize(Dag d, Dp x, int nr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nr) x.mass[d.root[i]] = 1.;
}

__global__ void transport(Dag d, Dp x, int start, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Parents already ran on this stream. Gather in canonical transition
    // order so that FP64 roundoff cannot depend on warp arrival order.
    double f = 0.;
    if (i < count) {
        int row = start + i;
        f = x.mass[row];
        auto a = d.incoming;
        for (int k = a.start[row]; k < a.start[row + 1]; ++k)
            f += x.push[a.transition[k]];
        x.mass[row] = f;
    }
    if (!__any_sync(0xffffffffu, f != 0.)) return;
    i += start;
    int p = f != 0. ? d.start[i] : 0, end = f != 0. ? d.start[i + 1] : 0;
    double occupied = 0., extra = 0., ends = p == end ? f : 0.;
    for (int j = p; j < end; j++) {
        double push = f * x.prob[d.at(i, p, j)];
        if (push == 0.) continue;
        int4 z = d.slot[d.at(i, p, j)];
        x.push[j] = push;
        extra += push * (z.w & 31);
        if (z.y < 0) occupied += push;
    }
#pragma unroll
    for (int h = 16; h; h >>= 1) {
        occupied += __shfl_down_sync(0xffffffffu, occupied, h);
        extra += __shfl_down_sync(0xffffffffu, extra, h);
        ends += __shfl_down_sync(0xffffffffu, ends, h);
    }
    if (!(threadIdx.x & 31)) {
        if (occupied) atomicAdd(&x.stat->traversals, occupied);
        if (extra) atomicAdd(&x.stat->extra, extra);
        if (ends) atomicAdd(&x.stat->ends, ends);
    }
}

// One warp per resource computes 1 - total usage with a fixed tree.
__global__ void price_gradient(Dag d, Dp x, int nc) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= nc) return;
    int row = d.stride + i, lane = threadIdx.x % 32;
    auto a = d.incoming;
    double load = 0.;
    for (int k = a.start[row] + lane; k < a.start[row + 1]; k += 32)
        load += x.push[a.transition[k]];
    for (int h = 16; h; h >>= 1)
        load += __shfl_down_sync(0xffffffffu, load, h);
    if (!lane) x.grad[i] = 1. - load;
}

template <bool Hard> __global__ void summarize(Dag d, Dp x, int nr, int nc, int terminals, int base) {
    __shared__ double v[nt], h[nt], pg[nt], vi[nt];
    int i = threadIdx.x;
    double u = 0., r = 0., f = 0., o = 0.;
    for (int j = i; j < nc; j += nt) {
        double y = x.price[j], g = x.grad[j];
        u -= y;
        r -= y;
        o = fmax(o, -g);
        f = fmax(f, fabs(fmin(y, g)));
        if (!isfinite(g) || !isfinite(y) || y < 0.) atomicMax(&x.stat->bad, 1);
    }
    for (int j = i; j < nr; j += nt) {
        u += x.value[d.root[j]];
        if (Hard) r += x.opt[d.root[j]];
    }
    v[i] = u;
    h[i] = r;
    pg[i] = f;
    vi[i] = o;
    __syncthreads();
    for (int z = nt / 2; z; z >>= 1) {
        if (i < z) {
            v[i] += v[i + z];
            h[i] += h[i + z];
            pg[i] = fmax(pg[i], pg[i + z]);
            vi[i] = fmax(vi[i], vi[i + z]);
        }
        __syncthreads();
    }
    if (!i) {
        auto &s = *x.stat;
        s.smooth = base + v[0];
        s.bound = Hard ? base + h[0] : s.smooth;
        s.violation = vi[0];
        s.projected = pg[0];
        if (!isfinite(s.smooth) || !isfinite(s.bound) || !isfinite(s.traversals) || !isfinite(s.extra) ||
            !isfinite(s.ends) || fabs(s.traversals - base - s.extra) > 2.e-6 ||
            fabs(s.ends - terminals) > 1.e-7 || s.smooth > s.bound + 1.e-7)
            s.bad = 2;
    }
}

struct Distribution {
    Buffer<double> value, opt, prob, mass, price, grad, push;
    Buffer<Summary> stat;
    Dp x{};
    Summary stats{};
    int nc, nr, base, terminals;

    void init(const Network &g, const Bounds &b, const Layout &l) {
        value.allocate(l.n);
        opt.allocate(l.n);
        prob.allocate(8 * l.n + l.ops);
        mass.allocate(l.n);
        push.allocate(l.ops);
        nc = g.a.nc;
        nr = g.report.classes;
        base = b.h.cost;
        terminals = g.report.demands;
        price.allocate(nc);
        price.fill_all();
        grad.allocate(nc);
        stat.allocate(1);
        x = {g.edges2.p, value.p, opt.p, prob.p, mass.p, price.p, grad.p, push.p, stat.p};
    }

    template <bool Hard = true> void launch(const Layout &l, double T, cudaStream_t s = nullptr) {
        checked(cudaMemsetAsync(x.stat, 0, sizeof(Summary), s));
        checked(cudaMemsetAsync(x.mass, 0, l.n * sizeof(double), s));
        checked(cudaMemsetAsync(x.push, 0, l.ops * sizeof(double), s));
        initialize<<<blocks(nr), nt, 0, s>>>(l.d, x, nr);
        for (int k = 0; k <= l.depth; k++) {
            int n = l.first[k + 1] - l.first[k];
            if (n) minimize<Hard><<<blocks(n), nt, 0, s>>>(l.d, x, l.first[k], n, T);
        }
        for (int k = l.depth; k >= 0; k--) {
            int n = l.first[k + 1] - l.first[k];
            if (n) transport<<<blocks(n), nt, 0, s>>>(l.d, x, l.first[k], n);
        }
        price_gradient<<<blocks(32 * nc), nt, 0, s>>>(l.d, x, nc);
        summarize<Hard><<<1, nt, 0, s>>>(l.d, x, nr, nc, terminals, base);
        checked(cudaGetLastError());
    }

    bool evaluate(const Layout &l, double T) {
        launch(l, T);
        stats = stat.get();
        return !stats.bad;
    }
};
} // namespace ihpr_star::branching
