#pragma once
#include "prices.cuh"

namespace ihpr_star::branching::corridor {
// For every joint path state store the smallest known excess over a
// cheapest completion. Integer reduced costs make the increments telescope.
struct Census {
    int bad, edges, pairs, links, nodes, capacities, live;
    double paid, lost, err, excess;
};

struct Scan {
    int *mask, *stamp;
    Word *prefix;
    double *flow, *demand, *use;
    int *touch;
    Census *stats;

    __device__ void offer(Queue q, int epoch, int id, Word f) const {
        if (atomicMin(prefix + id, f) > f && atomicExch(stamp + id, epoch) != epoch) walks::push(q, id);
    }
};

__global__ void seed(Dag d, Scan c, int n, Queue q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c.offer(q, 0, d.row[d.root[i]].id, 0);
}

__global__ void forward(Labels a, Dp x, const Word *dist, Scan c, Queue q, Queue out, int n, int epoch,
                        Word width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int id = q.ids[i], v = id >> 4, s = id & 15;
    Word paid = atomicAdd(c.prefix + id, 0ULL), base = dist[id] >> 16;
    if (dist[id] >= top || paid > width) {
        atomicMax(&c.stats->bad, 1);
        return;
    }
    for (int j = a.out.offset[v]; j < a.out.offset[v + 1]; j++) {
        int arc = a.out.arc[j];
        auto e = a.edge[arc];
        if ((s & e.mask) != s) continue;
        int b = 16 * e.v + s;
        if (dist[b] >= top) continue;
        double f = e.first < 0 ? 0. : x.price[e.first], h = e.second < 0 ? 0. : x.price[e.second];
        Word w = (1ULL << 32) + Word(ceil(units * f)) + Word(ceil(units * h)) + (dist[b] >> 16);
        if (w < base) {
            atomicMax(&c.stats->bad, 2);
            continue;
        }
        Word r = paid + (w - base);
        if (r <= width) {
            atomicOr(c.mask + arc, s);
            c.offer(out, epoch, b, r);
        }
    }
    for (int h = (s - 1) & s; h; h = (h - 1) & s) {
        int b = 16 * v + h, k = 16 * v + (h ^ s);
        if (dist[b] >= top || dist[k] >= top) continue;
        Word w = (dist[b] >> 16) + (dist[k] >> 16);
        if (w < base) {
            atomicMax(&c.stats->bad, 3);
            continue;
        }
        Word r = paid + (w - base);
        if (r <= width) c.offer(out, epoch, b, r);
    }
}

__global__ void visits(Dag d, Dp x, Scan c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || x.mass[i] <= 0.) return;
    int s = d.row[i].id & 15;
    for (int j = d.start[i]; j < d.start[i + 1]; j++) {
        auto z = d.action[j];
        double f = x.mass[i] * x.prob[d.at(i, d.start[i], j)];
        if (z.edge < 0 || f == 0.) continue;
        for (int h = s; h; h &= h - 1)
            atomicAdd(c.flow + 4 * z.edge + __ffs(h) - 1, f);
    }
}

__global__ void active(const Edge *arcs, Scan c, int n, double floor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int a = c.mask[i];
    double mx = 0.;
    auto e = arcs[i];
    for (int k = 0; k < 4; k++) {
        double x = c.flow[4 * i + k];
        if (x > floor) a |= 1 << k;
        if (a & (1 << k)) {
            mx = fmax(mx, x);
            atomicAdd(c.demand + 4 * e.u + k, x);
            atomicAdd(c.demand + 4 * e.v + k, -x);
        } else if (x > 0.)
            atomicAdd(&c.stats->lost, x);
    }
    c.mask[i] = a;
    if (!a) return;
    if ((a & e.mask) != a) atomicMax(&c.stats->bad, 4);
    int deg = __popc(a);
    atomicAdd(&c.stats->edges, 1);
    atomicAdd(&c.stats->pairs, deg);
    if (deg > 1) atomicAdd(&c.stats->links, deg);
    if (e.first >= 0) {
        atomicAdd(c.touch + e.first, 1);
        atomicAdd(c.use + e.first, mx);
    }
    if (e.second >= 0) {
        atomicAdd(c.touch + e.second, 1);
        atomicAdd(c.use + e.second, mx);
    }
    atomicAdd(&c.stats->paid, mx);
}

__global__ void check(Labels a, PairMap p, Dp x, Scan c, int nv, int nc, double cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nc) {
        if (c.touch[i] > 1 || x.price[i] > 1.e-9) atomicAdd(&c.stats->capacities, 1);
        if (c.use[i] >= cap || x.price[i] > 1.e-7) atomicAdd(&c.stats->live, 1);
        if (c.use[i] > 1.)
            atomicMax(reinterpret_cast<Word *>(&c.stats->excess),
                      Word(__double_as_longlong(c.use[i] - 1.)));
    }
    if (i >= nv) return;
    int root = a.node[i].root, mask = 0;
    for (int j = a.out.offset[i]; j < a.out.offset[i + 1]; j++)
        mask |= c.mask[a.out.arc[j]];
    for (int j = a.in.offset[i]; j < a.in.offset[i + 1]; j++)
        mask |= c.mask[a.in.arc[j]];
    if (mask) atomicAdd(&c.stats->nodes, __popc(mask));
    for (int k = 0; k < p.dim[root]; k++) {
        double r =
            c.demand[4 * i + k] - (p.node[p.source[root]] == i) + (p.node[p.sinks[4 * root + k]] == i);
        if (r != 0.) atomicAdd(&c.stats->err, r * r);
    }
}

struct Corridor {
    Buffer<int> mask, stamp, touch;
    Buffer<Word> prefix;
    Buffer<double> flow, demand, use;
    Buffer<Census> stats;
    Scan c{};
    Census h{};
    int steps = 0;

    void init(const Network &g) {
        int n = g.report.vertices, e = g.report.arcs, m = g.a.nc;
        mask.allocate(e);
        mask.fill_all();
        stamp.allocate(16 * n);
        prefix.allocate(16 * n);
        flow.allocate(4 * e);
        flow.fill_all();
        demand.allocate(4 * n);
        touch.allocate(m);
        use.allocate(m);
        stats.allocate(1);
        c = {mask.p, stamp.p, prefix.p, flow.p, demand.p, use.p, touch.p, stats.p};
    }

    void warm(const Layout &l, const Distribution &f) {
        flow.fill_all();
        visits<<<blocks(l.n), nt>>>(l.d, f.x, c, l.n);
    }

    bool extend(const Network &g, const Bounds &b, const Layout &l, const Distribution &f, Pricing &p,
                double width, double floor = 1.e-9, double keep = .64) {
        if (!(width >= 0. && width <= 50.)) return false;
        stamp.fill_all(255);
        prefix.fill_all(255);
        stats.fill_all();
        use.fill_all();
        demand.fill_all();
        touch.fill_all();
        p.len.fill_all();
        Queue x{p.qa.p, p.len.p}, y{p.qb.p, p.len.p + 1};
        seed<<<blocks(g.report.classes), nt>>>(l.d, c, g.report.classes, x);
        for (steps = 0; steps < 1024; steps++) {
            int count = 0;
            checked(cudaMemcpy(&count, x.length, sizeof(int), cudaMemcpyDeviceToHost));
            if (!count) break;
            if (count < 0 || count > 16 * g.report.vertices) return false;
            checked(cudaMemsetAsync(y.length, 0, sizeof(int)));
            forward<<<blocks(count), nt>>>(b.a, f.x, p.label.p, c, x, y, count, steps + 1,
                                           Word(ceil(width * units)));
            std::swap(x, y);
        }
        if (steps == 1024) return false;
        active<<<blocks(g.report.arcs), nt>>>(b.a.edge, c, g.report.arcs, floor);
        check<<<blocks(std::max(g.report.vertices, g.a.nc)), nt>>>(b.a, g.p, f.x, c, g.report.vertices,
                                                                   g.a.nc, keep);
        checked(cudaGetLastError());
        h = stats.get();
        return !h.bad && h.edges > 0 && std::isfinite(h.err) && std::isfinite(h.paid);
    }
};
} // namespace ihpr_star::branching::corridor
