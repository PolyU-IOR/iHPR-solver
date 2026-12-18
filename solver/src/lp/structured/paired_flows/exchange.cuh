#pragma once
#include "fractional.cuh"
#include "distance.cuh"
#include "saddle.cuh"

namespace ihpr_star::branching::exchange {
using fractional::Workspace;

struct Gap {
    double tree, paid, above, excess;
    int bad, gates;
};

struct Work {
    double *fee, *use;
    int *keep;
    Gap *info;
};

__device__ inline void peak(double *w, double v) {
    if (v > 0.) atomicMax(reinterpret_cast<Word *>(w), Word(__double_as_longlong(v)));
}

__global__ void update_price(Dp x, Workspace w, Work t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto p = w.a.p;
    if (i >= p.nc) return;
    int id = p.cap(i);
    double a = id >= 0 ? w.now.z[p.n + id - p.eq] : 0.;
    if (!(a >= 0. && a < 25.)) atomicMax(&t.info->bad, 1);
    x.price[i] = a;
    if (id >= 0) t.keep[i] = 1;
}

__global__ void read_flow(Labels a, Dp x, Workspace w, Work t, corridor::Scan c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.a.p.ne) return;
    int s = c.mask[i];
    if (!s) return;
    auto e = a.edge[i];
    int k = w.a.p.visit[i];
    double mx = 0.;
    for (int h = s; h; h &= h - 1) {
        int l = __ffs(h) - 1;
        double v = w.now.x[k++];
        if (!(v >= 0. && isfinite(v))) atomicMax(&t.info->bad, 2);
        c.flow[4 * i + l] = v;
        mx = fmax(mx, v);
    }
    atomicAdd(t.fee + a.node[e.u].root, split::rate(e, x.price) * mx);
    if (e.first >= 0) atomicAdd(t.use + e.first, mx);
    if (e.second >= 0) atomicAdd(t.use + e.second, mx);
}

__global__ void audit_caps(Work t, int nc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nc) return;
    double d = t.use[i] - 1.;
    peak(&t.info->excess, d);
    if (d > 1.e-7 && !t.keep[i]) {
        atomicAdd(&t.info->gates, 1);
        t.keep[i] = 1;
    }
}

__global__ void audit_groups(Work t, PairMap p, Weighted x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !p.dim[i]) return;
    Word len = x.label[16 * p.node[p.source[i]] + (1 << p.dim[i]) - 1];
    if (len >= top) {
        atomicMax(&t.info->bad, 3);
        return;
    }
    double best = double(len >> 16) / units, paid = t.fee[i];
    atomicAdd(&t.info->tree, best);
    atomicAdd(&t.info->paid, paid);
    if (paid > best) {
        atomicAdd(&t.info->above, paid - best);
    }
}

// Reuse the balance and link ordering of the unchanged restricted arcs.
// Capacity rows can enter at different positions, indexed by their raw id.
__global__ void carry(Workspace w, Workspace v, const double *use) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto a = w.a.p, b = v.a.p;
    if (i < a.n) {
        v.now.x[i] = w.now.x[i];
        v.now.z[i] = w.now.z[i];
    }
    if (i < a.eq) v.now.y[i] = w.now.y[i];
    if (i < a.m - a.eq - a.caps) {
        int j = a.n + a.caps + i, k = b.n + b.caps + i;
        v.now.x[k] = w.now.x[j];
        v.now.z[k] = w.now.z[j];
        v.now.y[b.eq + b.caps + i] = w.now.y[a.eq + a.caps + i];
    }
    if (i >= b.nc) return;
    int j = a.cap(i), k = b.cap(i);
    if (k < 0) return;
    int dest = b.n + k - b.eq;
    if (j >= 0) {
        int src = a.n + j - a.eq;
        v.now.x[dest] = w.now.x[src];
        v.now.z[dest] = w.now.z[src];
        v.now.y[k] = w.now.y[j];
    } else {
        v.now.x[dest] = fmax(0., 1. - use[i]);
        v.now.z[dest] = v.now.y[k] = 0.;
    }
}

__global__ void reopen(Workspace w, double mu) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n) return;
    double d = w.now.x[i] - w.now.z[i];
    double s = .5 * (sqrt(d * d + 4. * mu) + fabs(d));
    w.now.x[i] = d >= 0. ? s : mu / s;
    w.now.z[i] = d >= 0. ? mu / s : s;
}

inline bool reprice(const Network &g, Labels a, Dp x, Pricing &p) {
    p.mark.fill_all(255);
    p.label.fill_all(255);
    p.len.fill_all();
    p.stats.fill_all();
    Queue u{p.qa.p, p.len.p}, v{p.qb.p, p.len.p + 1};
    weighted_seed<<<blocks(g.a.n), nt>>>(g.p, g.a.n, p.t, u);
    for (int step = 0; step < 1024; step++) {
        int n = 0;
        checked(cudaMemcpy(&n, u.length, sizeof(int), cudaMemcpyDeviceToHost));
        if (!n) return !p.stats.get().bad;
        if (n < 0 || n > 16 * g.report.vertices) return false;
        checked(cudaMemsetAsync(v.length, 0, sizeof(int)));
        weighted_extend<<<blocks(n), nt>>>(a, x, p.t, step + 1, u, v, n);
        std::swap(u, v);
    }
    return false;
}

// Price the first restricted interior iteration with the same lengths that
// admitted paths. Retain conservation potentials, resource charges and
// paid-edge multipliers in their own row order.
__global__ void seed_prices(Workspace w, Labels a, PairMap g, corridor::Scan c, split::Potential d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto p = w.a.p;
    if (i < p.nc) {
        int j = p.cap(i);
        if (j >= 0) w.now.y[j] = w.a.ref[j];
    }
    if (i < p.nv) {
        int root = a.node[i].root;
        for (int k = 0; k < 4; k++) {
            int l = i * 4 + k, row = p.node[l];
            if (row == p.node[l + 1]) continue;
            int from = g.node[g.source[root]] * 4 + k;
            double ceiling = double(d.suffix[from]) / split::quanta;
            double cost = double(d.suffix[l]) / split::quanta;
            w.now.y[row] = fmin(ceiling, cost) - .5 * ceiling;
        }
    }
    if (i < p.ne && p.link[i + 1] != p.link[i]) {
        int row = p.eq + p.caps + p.link[i];
        for (int h = c.mask[i]; h; h &= h - 1)
            w.now.y[row++] = -d.length[i].v[__ffs(h) - 1];
    }
}

__global__ void centralize(Workspace w, double mu) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= w.n) return;
    auto p = w.a.p;
    double x = 0.;
    if (j < p.n)
        x = w.a.initial[j];
    else {
        int i = j - p.n + p.eq;
        auto a = w.a.a;
        x = w.a.b[i];
        for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++)
            x -= a.value[k] * w.a.initial[a.colIndex[k]];
    }
    double z = w.coef(j) - w.col(j, w.now.y);
    double delta = fmax(0., x) - z;
    double high = .5 * (sqrt(delta * delta + 4. * mu) + fabs(delta));
    w.now.x[j] = delta >= 0. ? high : mu / high;
    w.now.z[j] = delta < 0. ? high : mu / high;
}

// Transport the fitted cost split to the resource vector just produced
// by the previous exchange. The ratio is finite since each arc costs
// at least one. The next restricted LP uses these prices only as a start.
__global__ void shift_length(Labels a, int n, const double *price, split::Envelope e, split::Potential d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    double w = split::rate(a.edge[j], price);
    double factor = w / e.charge[j];
    for (int k = 0; k < 4; k++)
        d.length[j].v[k] *= factor;
    e.charge[j] = w;
}

// Estimate activity on all resource rows without forming their normal graph.
__global__ void foresee(Workspace w, int *keep, double min_use) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.a.p.nc) return;
    int j = w.a.p.cap(i);
    if (j < 0) return;
    auto a = w.a.a;
    double load = 0.;
    for (int k = a.rowPtr[j]; k < a.rowPtr[j + 1]; ++k)
        load += a.value[k] * w.now.x[a.colIndex[k]];
    if (load >= min_use || w.now.y[j] < -1.e-7) keep[i] = 1;
}

struct Exchange {
    corridor::Corridor c;
    split::Slabs slabs;
    split::Projection proj;
    split::Distances dist;
    Buffer<double> fee, use, dual;
    Buffer<int> keep;
    Buffer<Gap> stats;
    Work t{};
    Gap h{};
    double lower = 0., upper = 0.;

    bool split_prices(const Network &H, const Bounds &b, Pricing &oracle, const double *fees, int sweep) {
        proj.first(H, b.a, slabs.e);
        for (int k : {192, 576, 1248}) {
            if (k >= sweep || !proj.h.vertices) break;
            proj.solve(H, b.a, slabs.e, k);
            if (!dist.assess(H, b.a, oracle, slabs.e, fees)) return false;
            proj.activate(H, b.a, slabs.e.delta, 1.e-6);
        }
        proj.solve(H, b.a, slabs.e, sweep);
        return true;
    }

    bool init(const Network &H, const Bounds &b, const Layout &l, const Distribution &x, Pricing &oracle,
              int sweep, double width = .18, double cut = .002) {
        c.init(H);
        c.warm(l, x);
        slabs.init(H);
        proj.init(H);
        dist.init(H, proj.length.p);
        fee.allocate(H.a.n);
        use.allocate(H.a.nc);
        keep.allocate(H.a.nc);
        keep.fill_all();
        dual.allocate(H.a.nc);
        stats.allocate(1);
        t = {fee.p, use.p, keep.p, stats.p};
        if (!slabs.bound(H, b.a, oracle, x.x.price)) return false;
        if (!split_prices(H, b, oracle, x.x.price, sweep)) return false;
        if (!dist.assess(H, b.a, oracle, slabs.e, x.x.price, c.mask.p, cut)) return false;
        return c.extend(H, b, l, x, oracle, width);
    }

    bool extract(const Network &H, const Bounds &b, Distribution &x, Pricing &oracle, Workspace w) {
        fee.fill_all();
        use.fill_all();
        stats.fill_all();
        update_price<<<blocks(H.a.nc), nt>>>(x.x, w, t);
        read_flow<<<blocks(H.report.arcs), nt>>>(b.a, x.x, w, t, c.c);
        audit_caps<<<blocks(H.a.nc), nt>>>(t, H.a.nc);
        h = stats.get();
        if (h.bad || !reprice(H, b.a, x.x, oracle)) return false;
        audit_groups<<<blocks(H.a.n), nt>>>(t, H.p, oracle.t, H.a.n);
        checked(cudaGetLastError());
        h = stats.get();
        return !h.bad && std::isfinite(h.paid + h.tree + h.above + h.excess);
    }

    bool prices(const Network &H, const Bounds &b, const Distribution &x, Pricing &oracle, int sweep) {
        checked(cudaMemcpy(dual.p, x.x.price, H.a.nc * sizeof(double), cudaMemcpyDeviceToDevice));
        if (!slabs.bound(H, b.a, oracle, dual.p, fee.p)) return false;
        if (!split_prices(H, b, oracle, dual.p, sweep)) return false;
        if (!dist.assess(H, b.a, oracle, slabs.e, dual.p)) return false;
        lower = dist.h.net - dist.h.charge;
        return true;
    }

    bool solve(const Network &H, const Bounds &b, const Layout &l, Distribution &x, Pricing &oracle) {
        constexpr double keep_threshold = .97;
        constexpr double band = .24;
        if (!init(H, b, l, x, oracle, 1536)) return false;
        constexpr double schedule[] = {.025, .012, .008, .005, .004};
        for (int k = 0; k < 5; k++) {
            fractional::Matrix A;
            // Forecast active gates on the expanded support. Include every
            // resource for this predictor, at the cost of sparse products
            // only. Discard the forecast point before the Newton solve.
            bool refresh = k == 1;
            if (refresh) {
                keep.fill_all();
                fractional::Matrix D;
                if (!D.build(H, b, x, c, 0.)) return false;
                saddle::Pilot Q;
                Q.init(D, schedule[k]);
                auto u = D.t.p;
                seed_prices<<<blocks(std::max({u.nv, u.ne, u.nc})), nt>>>(Q.w, b.a, H.p, c.c, dist.d);
                Q.run(4, .5);
                foresee<<<blocks(u.nc), nt>>>(Q.w, keep.p, .99);
                checked(cudaGetLastError());
            }
            if (!A.build(H, b, x, c, refresh ? .99 : keep_threshold, keep.p)) return false;
            if (!k) {
                // Use a short saddle iteration to generate new candidate paths.
                // The provisional primal never supplies a stopping certificate.
                saddle::Pilot P;
                P.init(A, schedule[k]);
                auto a = A.t.p;
                seed_prices<<<blocks(std::max({a.nv, a.ne, a.nc})), nt>>>(P.w, b.a, H.p, c.c, dist.d);
                P.run(4, .5);
                if (!extract(H, b, x, oracle, P.w)) return false;
                if (!c.extend(H, b, l, x, oracle, band)) return false;
                continue;
            }
            fractional::Solver S;
            if (!S.init(A, schedule[k])) return false;
            {
                int n = H.report.arcs;
                shift_length<<<blocks(n), nt>>>(b.a, n, x.x.price, slabs.e, dist.d);
                if (!dist.distances<false>(H, b.a, oracle)) return false;
            }
            {
                auto p = A.t.p;
                seed_prices<<<blocks(std::max({p.nv, p.ne, p.nc})), nt>>>(S.w, b.a, H.p, c.c, dist.d);
                centralize<<<S.grid, nt>>>(S.w, 3.e-4);
                checked(cudaGetLastError());
            }
            if (refresh) {
                S.w.penalty = 1.e-6;
                S.w.anchor = A.t.initial;
            }
            bool ok = S.run(80, 1.e-6);
            if (ok) ok = extract(H, b, x, oracle, S.w);
            if (!ok) return false;
            if ((!h.gates || refresh) && h.above < .001) {
                proj.rate = 1.35;
                proj.decay = 5.;
                if (!prices(H, b, x, oracle, 1600)) return false;
                fractional::Matrix B;
                fractional::Solver F;
                bool enlarge = refresh && h.gates;
                if (enlarge) {
                    // Reinsert every violated row and every nearly saturated
                    // gate, then audit the complete capacity vector again.
                    checked(cudaMemcpy(c.c.use, t.use, H.a.nc * sizeof(double), cudaMemcpyDeviceToDevice));
                    if (!B.build(H, b, x, c, .95, keep.p) || !F.init(B, 0.)) return false;
                    auto a = A.t.p, u = B.t.p;
                    if (a.n != u.n || a.eq != u.eq || a.m - a.caps != u.m - u.caps || a.caps > u.caps)
                        return false;
                    F.w.penalty = S.w.penalty;
                    F.w.anchor = A.t.initial;
                    carry<<<blocks(std::max({a.n, a.m, a.nc})), nt>>>(S.w, F.w, t.use);
                }
                auto &E = enlarge ? F : S;
                reopen<<<E.grid, nt>>>(E.w, 1.e-6);
                E.w.prox = 0.;
                bool exact = E.run(60, 4.e-8);
                upper = E.t.cost;
                if (exact) exact = extract(H, b, x, oracle, E.w);
                if (exact && h.excess <= 1.e-7 &&
                    upper - lower > 2.e-7 * (1. + fabs(upper) + fabs(lower))) {
                    proj.activate(H, b.a, slabs.e.delta, 1.e-6);
                    proj.solve(H, b.a, slabs.e, 3400);
                    if (!dist.assess(H, b.a, oracle, slabs.e, dual.p)) return false;
                    lower = dist.h.net - dist.h.charge;
                }
                return exact && h.excess <= 1.e-7;
            }
            if (!c.extend(H, b, l, x, oracle, .09)) return false;
        }
        return false;
    }
};
} // namespace ihpr_star::branching::exchange
