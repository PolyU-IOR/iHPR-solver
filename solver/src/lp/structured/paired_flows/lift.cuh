#pragma once
#include "exchange.cuh"
#include "../shared_walks/lift.cuh"

namespace ihpr_star::branching::lift {
using walks::Money;
using walks::unit;
using walks::infty;
using walks::Output;
using walks::Prices;

__global__ void resources(Graph g, Raw a, Prices p, Output out, const double *shadow) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.nc) return;
    double d = shadow[i];
    if (!(d >= 0. && d <= 64.)) {
        a.bad(61);
        return;
    }
    Money m = Money(ceil(d * unit));
    p.price[g.cap[i]] = m;
    out.y[g.cap[i]] = -double(m) / unit;
}

__global__ void centers(Graph g, Raw a, Prices p, Output out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.ng) return;
    int j = g.centers[i];
    int2 u = g.ends[j];
    Money available = unit + (u.x ? p.price[u.x - 1] : 0) + (u.y ? p.price[u.y - 1] : 0);
    out.z[j] = double(available) / unit;
}

__global__ void distribute(Graph g, Raw a, PairMap p, Labels l, Prices t, Output out,
                           const split::Four *length, const double *flow, int ne) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne) return;
    auto e = l.edge[i];
    int j = e.paid, mask = 0;
    Money available = Money(out.z[j] * unit);
    double mx = 0.;
    for (int k = 0; k < g.cnt[j]; k++) {
        int f = g.group[j].leaf[k], u = a.leaf[f];
        if (u < 0) continue;
        int bit = p.bit[a.owner[u]], h = __ffs(bit) - 1;
        if (!bit || h > 3 || !(bit & e.mask) || (mask & bit)) {
            a.bad(62);
            return;
        }
        mask |= bit;
        double v = flow[4 * i + h], d = length[i].v[h];
        if (!(v >= 0. && v <= 1. + 1.e-7 && d >= 0. && d <= 128.)) {
            a.bad(63);
            return;
        }
        Money cost = Money(floor(d * unit));
        if (cost > available) cost = available;
        available -= cost;
        t.charge[f] = cost;
        out.y[g.link[f]] = -double(cost) / unit;
        out.x[f] = fmin(v, 1.);
        mx = fmax(mx, out.x[f]);
    }
    if (mask != e.mask) a.bad(64);
    out.x[j] = mx;
    out.z[j] = double(available) / unit;
}

// The two terminal demands in each component share the shortest signed
// distance. Both may receive floor(distance / 2). All original incidences
// are kept in the two signed sweeps, including every excluded edge.
template <bool Extend> __global__ void terminals(Graph g, Raw a, longlong2 *v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n) return;
    bool end = g.al[g.eq[i]] == 1.;
    if (Extend) {
        Money d = end ? v[i].x : 0;
        if (d < 0 || d >= infty) {
            a.bad(65);
            return;
        }
        v[i] = make_longlong2(0, -(d / 2));
    } else
        v[i] = make_longlong2(infty, end ? 0 : infty);
}

struct Certificate {
    Buffer<double> x, y, z;
    int radius = 0, extension = 0;

    bool lift(Network &net, Labels labels, const exchange::Exchange &e, int nnz) {
        Graph g = net.graph;
        Raw a = net.a;
        x.allocate(g.n);
        y.allocate(g.m);
        z.allocate(g.n);
        x.fill_all();
        y.fill_all();
        z.fill_all();
        Output out{x.p, y.p, z.p};
        Buffer<Money> price(g.m), charge(g.n);
        price.fill_all();
        charge.fill_all();
        Buffer<walks::Incidence> edges(nnz);
        Buffer<longlong2> U(a.n), V(a.n);
        Buffer<int> changed(1);
        Prices p{price.p, charge.p, edges.p, changed.p};
        resources<<<blocks(a.nc), nt>>>(g, a, p, out, e.dual.p);
        centers<<<blocks(a.ng), nt>>>(g, a, p, out);
        distribute<<<blocks(net.report.arcs), nt>>>(g, a, net.p, labels, p, out, e.proj.length.p,
                                                    e.c.flow.p, net.report.arcs);
        if (!net.refresh()) return false;
        walks::full_arcs<<<blocks(a.n), nt>>>(g, a, p, U.p);
        terminals<false><<<blocks(a.n), nt>>>(g, a, U.p);
        radius = walks::propagate(g, a, p, U, V);
        if (radius < 0) return false;
        terminals<true><<<blocks(a.n), nt>>>(g, a, U.p);
        if (!net.refresh()) return false;
        extension = walks::propagate(g, a, p, U, V);
        if (extension < 0) return false;
        walks::prices_to_rows<<<blocks(a.n), nt>>>(g, a, U.p, out);
        walks::original_slack<<<blocks(g.n), nt>>>(g, a, p, out);
        return net.refresh();
    }
};
} // namespace ihpr_star::branching::lift
