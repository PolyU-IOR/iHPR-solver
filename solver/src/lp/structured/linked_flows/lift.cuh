#pragma once
#include "transport.cuh"

namespace ihpr_transit::lifting {
__global__ void potentials(Raw g, Groups q, State s, Result out, double *dist) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m) return;
    Vertex v = g.v[i];
    if (v.role == Side) out.y[i] = -s.y[v.tag];
    if (v.role == Match) out.y[i] = -s.u[g.v[g.e[v.tag].from].tag];
    dist[i] = INFINITY;
}

// For a single closure, unmarked transitions have nonpositive potential
// differences. Across a mark the difference equals its linking price.
__global__ void lift_cuts(closures::Family a, Operator model, State s, Result out) {
    int row = blockIdx.x, k = a.part[row];
    double price = -s.y[model.d + row];
    if (price == 0.) return;
    int b = a.q.offset[k], e = a.q.offset[k + 1];
    if (!threadIdx.x) atomicAdd(out.y + a.q.source[k], price);
    for (int j = b + threadIdx.x; j < e; j += nt) {
        int w = row * words + (j - b) / 32;
        unsigned bit = 1u << ((j - b) % 32);
        auto arc = a.g.e[a.q.gate[j]];
        if (!(a.right[w] & bit)) atomicAdd(out.y + arc.from, price);
        if (!(a.left[w] & bit)) atomicAdd(out.y + arc.to, price);
    }
}

__global__ void lengths(Raw g, matrix::Rows sides, State s, Result out) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n || g.e[j].aux == 1) return;
    double c = g.c[j];
    for (int t = sides.ptr[j]; t < sides.ptr[j + 1]; t++)
        c += s.y[sides.id[t] - 1];
    int a = g.e[j].match;
    if (a >= 0) c -= out.y[g.e[a].match];
    out.z[j] = c;
}

__global__ void distance(Raw g, Result out, const double *from, double *to) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m || g.v[i].role != Primary) return;
    double best = INFINITY;
    for (int t = g.a.rowPtr[i]; t < g.a.rowPtr[i + 1]; t++) {
        if (g.a.value[t] < 0.) continue;
        int j = g.a.colIndex[t], k = g.e[j].to;
        double c = out.z[j] + (k < 0 ? 0. : from[k]);
        best = fmin(best, c);
    }
    to[i] = best;
}

__global__ void lift_primary(Raw g, Result out, const double *d) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < g.m && g.v[i].role == Primary) {
        out.y[i] = d[i];
        if (!isfinite(d[i])) out.reject(8);
    }
}

__global__ void reduced(Raw g, Result out) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= g.n) return;
    auto a = g.e[j];
    double z = a.aux == 1 ? g.c[j] : out.z[j];
    if (a.aux == 1 && a.match >= 0) z += out.y[a.match];
    if (a.from >= 0) z -= out.y[a.from];
    if (a.to >= 0) z += out.y[a.to];
    out.z[j] = z;
    double value = out.x[j];
    if (!isfinite(z) || !isfinite(value)) {
        out.reject(9);
        return;
    }
    // Path and shipment sums can round one ulp above a bound. Restore
    // the box before testing all original balances and dual residuals.
    out.x[j] = fmin(g.u[j], fmax(g.l[j], value));
}

struct Recovery {
    Result out{};
    Record h{};
    Buffer<Record> report;
    Buffer<int> sizes, index;
    Buffer<double> flow, dist;

    bool valid() {
        checked(cudaGetLastError());
        h = report.get();
        return !h.bad;
    }

    bool run(const Network &net, const closures::List &cuts, const Model &model, Pilot &pilot, double *x,
             double *y, double *z, double tau = 1.e-9) {
        int count = net.h.parts;
        if (count < 1 || count > 128) return false;
        auto g = net.g;
        auto q = net.q;
        auto a = model.a;
        auto s = pilot.s;
        report.allocate(1);
        report.zero_async(1);
        sizes.allocate(count);
        sizes.zero_async(count);
        index.allocate(count * width);
        size_t storage = size_t(count) * width * width;
        flow.allocate(storage);
        flow.zero_async(storage);
        dist.allocate(2 * g.m);
        checked(cudaMemsetAsync(x, 0, g.n * sizeof(double)));
        checked(cudaMemsetAsync(y, 0, g.m * sizeof(double)));
        out = {x, y, z, sizes.p, index.p, flow.p, report.p};
        primal<<<blocks(a.n), nt>>>(net.paths.p, a, s, out, tau);
        marks<<<blocks(net.h.links), nt>>>(g, q, out);
        if (!valid()) return false;
        augment<<<count, nt>>>(q, out);
        if (!valid()) return false;
        ship<<<dim3(blocks(width * width), count), nt>>>(g, q, out);
        // Refresh the full W transpose prices after final repricing.
        apply<false><<<blocks(32 * a.r), nt>>>(a.wt, s.y + a.d, s.u);
        potentials<<<blocks(g.m), nt>>>(g, q, s, out, dist.p);
        lift_cuts<<<a.w.m, nt>>>(cuts.a, a, s, out);
        lengths<<<blocks(g.n), nt>>>(g, model.side.a, s, out);
        auto u = dist.p, v = u + g.m;
        for (int i = 0; i < max_depth; i++) {
            distance<<<blocks(g.m), nt>>>(g, out, u, v);
            std::swap(u, v);
        }
        lift_primary<<<blocks(g.m), nt>>>(g, out, u);
        reduced<<<blocks(g.n), nt>>>(g, out);
        return valid();
    }
};
} // namespace ihpr_transit::lifting
