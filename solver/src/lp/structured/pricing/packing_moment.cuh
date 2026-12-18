#pragma once
#include "../common/point.cuh"
#include "../../presolve/row_sparsify_device.h"
#include <chrono>
#include <cmath>

// A fractional packing with one priced epigraph. If every edge occurs
// in two unit-capacity sets and the mass saturates both covers, every
// packing row is tight. A local moment row can prove a global lower bound.
namespace ihpr_packing {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::checked;
using ihpr_device::nt;

struct Report {
    int bad = 0, t = -1, total = -1, packs = 0, moments = 0, priced = 0, winner = -1;
    double value = 0., level = 0., inverse = 0., cost = 0., error = 0.;
};

struct Edge {
    int first, second, price, moment, owner;
    double coeff, f, cap, origin;

    __device__ bool touches(int q) const { return first == q || second == q; }
};

struct Set {
    int row, extra;
    double cap_sum;
};

struct Model {
    int n, m;
    const int *p, *j;
    const double *a, *c, *l, *u, *b, *h;
    Edge *edges;
    Set *sets;
    int *flag;
    double *x, *y, *z;
    Report *s;

    __device__ void fail(int code) const { atomicCAS(&s->bad, 0, code); }
};

__global__ void columns(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    g.edges[j] = {-1, -1, -1, -1, -1, 0., 0., 0., 0.};
    g.x[j] = g.z[j] = 0.;
    if (g.l[j] != 0. || g.c[j] < 0. || !isfinite(g.c[j])) {
        g.fail(1);
        return;
    }
    if (g.c[j] == 0.) {
        if (g.u[j] != 1.) g.fail(2);
    } else if (atomicCAS(&g.s->t, -1, j) != -1 || !isinf(g.u[j]))
        g.fail(3);
}

// Ignore additional restrictions for constructing a proposal. They
// remain mandatory in the eventual validation on the complete raw CSR.
__global__ void classify(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int l = g.p[i], u = g.p[i + 1], t = g.s->t;
    g.flag[i] = 0;
    g.y[i] = 0.;
    if (g.b[i] == g.h[i] && g.b[i] > 0. && u - l == g.n - 1) {
        for (int k = l; k < u; k++)
            if (g.j[k] == t || g.a[k] != 1.) return;
        if (atomicCAS(&g.s->total, -1, i) != -1) g.fail(4);
        return;
    }
    if (u - l == 2 && g.b[i] == 0. && isinf(g.h[i])) {
        int a = g.j[l] == t ? l : u - 1, b = a == l ? u - 1 : l;
        if (g.j[a] != t || g.j[b] == t || g.a[a] != 1. || !(g.a[b] < 0.)) return;
        Edge &e = g.edges[g.j[b]];
        if (atomicCAS(&e.price, -1, i) != -1) {
            g.fail(5);
            return;
        }
        e.coeff = -g.a[b];
        atomicAdd(&g.s->priced, 1);
        return;
    }
    if (!isinf(g.b[i]) || g.h[i] != 1. || u == l || u - l > 2048) return;
    bool unit = true;
    for (int k = l; k < u; k++) {
        if (g.j[k] == t) return;
        unit &= g.a[k] == 1.;
    }
    if (!unit) {
        g.flag[i] = 1;
        return;
    }
    int id = atomicAdd(&g.s->packs, 1);
    g.sets[id] = {i, -1, 0.};
    for (int k = l; k < u; k++) {
        Edge &e = g.edges[g.j[k]];
        if (atomicCAS(&e.first, -1, id) != -1 && atomicCAS(&e.second, -1, id) != -1) g.fail(6);
    }
}

__global__ void audit(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || j == g.s->t) return;
    Edge e = g.edges[j];
    if (e.first < 0 || e.second < 0 || e.first == e.second || !isfinite(e.coeff)) g.fail(7);
}

__global__ void local_rows(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || !g.flag[i]) return;
    int l = g.p[i], u = g.p[i + 1];
    Edge a = g.edges[g.j[l]];
    bool one = true, two = true;
    for (int k = l; k < u; k++) {
        Edge e = g.edges[g.j[k]];
        one &= e.touches(a.first);
        two &= e.touches(a.second);
    }
    if (one == two) return;
    int q = one ? a.first : a.second;
    if (atomicCAS(&g.sets[q].extra, -1, i) != -1) {
        g.fail(8);
        return;
    }
    int ix = g.s->packs + atomicAdd(&g.s->moments, 1);
    for (int k = l; k < u; k++) {
        Edge &e = g.edges[g.j[k]];
        if (atomicCAS(&e.moment, -1, ix) != -1) {
            g.fail(9);
            return;
        }
        e.owner = q;
        e.f = g.a[k];
    }
}

struct Bound {
    double value, level, inv;
};

// Sum x=1, sum f*x<=1. At threshold l, l-1 <= sum (l-f)_+ x.
// Use x<=t/c on priced edges, and x<=1 elsewhere.
__global__ void bounds(Model g, Bound *out) {
    int q = blockIdx.x, k = threadIdx.x;
    Set h = g.sets[q];
    int b = g.p[h.row], end = g.p[h.row + 1];
    Bound top{};
    if (h.extra >= 0)
        for (int j = b + k; j < end; j += nt) {
            if (g.edges[g.j[j]].owner != q) continue;
            double level = g.edges[g.j[j]].f;
            if (level <= 1.) continue;
            double rhs = level - 1., den = 0.;
            for (int p = b; p < end; p++) {
                Edge e = g.edges[g.j[p]];
                double l = e.owner == q ? level - e.f : level;
                if (l > 0.) {
                    if (e.price < 0)
                        rhs -= l;
                    else
                        den += l / e.coeff;
                }
            }
            if (den > 0. && rhs > 0. && rhs / den > top.value) top = {rhs / den, level, 1. / den};
        }
    __shared__ Bound tmp[nt];
    tmp[k] = top;
    for (int step = nt / 2; step; step >>= 1) {
        __syncthreads();
        if (k < step && tmp[k + step].value > tmp[k].value) tmp[k] = tmp[k + step];
    }
    if (!k) out[q] = tmp[0];
}

__global__ void choose(Model g, const Bound *best, double tol) {
    if (blockIdx.x || threadIdx.x) return;
    Report &a = *g.s;
    for (int k = 0; k < a.packs; k++)
        if (best[k].value > a.value) {
            a.value = best[k].value;
            a.winner = k;
            a.inverse = best[k].inv;
            a.level = best[k].level;
        }
    if (a.winner < 0 || !(a.value > 0.) || !isfinite(a.value)) {
        g.fail(10);
        return;
    }
    double c = g.c[a.t];
    a.inverse *= c;
    g.x[a.t] = a.value + .01 * tol * (1. / c + a.value);
    double d = a.inverse * a.level;
    // Releasing the chosen cap price implements the row equality
    // without choosing a particular bipartition of the incidence graph.
    g.y[a.total] = 2. * d;
    for (int k = 0; k < a.packs; k++)
        g.y[g.sets[k].row] = (k == a.winner ? 0. : -d);
    g.y[g.sets[a.winner].extra] = -a.inverse;
}

__global__ void edge_bounds(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || j == g.s->t) return;
    const Report &a = *g.s;
    Edge &e = g.edges[j];
    double u = e.price < 0 ? 1. : fmin(1., g.x[a.t] / e.coeff);
    if (!(u > 0.) || !isfinite(u)) {
        g.fail(11);
        return;
    }
    e.cap = u;
    atomicAdd(&g.sets[e.first].cap_sum, u);
    atomicAdd(&g.sets[e.second].cap_sum, u);
    if (!e.touches(a.winner)) return;
    double d = a.inverse * (a.level - (e.owner == a.winner ? e.f : 0.));
    if (e.price >= 0 && d > 0.)
        g.y[e.price] = d / e.coeff;
    else
        g.z[j] = -d;
}

__global__ void base_points(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || j == g.s->t) return;
    Edge &e = g.edges[j];
    double r = g.sets[e.first].cap_sum * g.sets[e.second].cap_sum;
    double p = fmin(.85, rsqrt(r));
    e.origin = log(p / (1. - p));
    if (!isfinite(e.origin)) g.fail(12);
}

struct System {
    double *hessian, *rhs, *price, *backup;
    int size;
};

__device__ inline void add(double *H, int n, int i, int j, double v) {
    atomicAdd(H + max(i, j) + min(i, j) * n, v);
}

__device__ inline void accumulate(double *a, double v) {
    for (int k = 16; k; k >>= 1)
        v += __shfl_down_sync(0xffffffff, v, k);
    if (!(threadIdx.x & 31)) atomicAdd(a, v);
}

__global__ void init_system(Model g, System s) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= s.size) return;
    double a = s.price[k], z = k < g.s->packs ? 0. : exp(a);
    if (!isfinite(z)) {
        g.fail(13);
        return;
    }
    s.rhs[k] = 1. - z;
    s.hessian[k * (1 + s.size)] = z + 1.e-11;
    atomicAdd(&g.s->cost, z - a);
}

// Minimize the sum of bounded binary log partitions and slack
// exponentials, minus the target moments. All edge weights are positive.
__global__ void statistics(Model g, System s, bool derivatives) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double obj = 0.;
    if (j < g.n && j != g.s->t) {
        Edge e = g.edges[j];
        int l = e.first, r = e.second, q = e.moment;
        double h = e.origin + s.price[l] + s.price[r];
        if (q >= 0) h += e.f * s.price[q];
        double neg = exp(-fabs(h)), den = 1. + neg;
        double x = e.cap * (h >= 0. ? 1. : neg) / den;
        obj = e.cap * (fmax(h, 0.) + log1p(neg));
        g.x[j] = x;
        if (derivatives) {
            double w = e.cap * neg / (den * den);
            int n = s.size;
            atomicAdd(s.rhs + l, -x);
            atomicAdd(s.rhs + r, -x);
            add(s.hessian, n, l, l, w);
            add(s.hessian, n, r, r, w);
            add(s.hessian, n, l, r, w);
            if (q >= 0) {
                atomicAdd(s.rhs + q, -x * e.f);
                double u = e.f * w;
                add(s.hessian, n, q, l, u);
                add(s.hessian, n, q, r, u);
                add(s.hessian, n, q, q, u * e.f);
            }
        }
    }
    accumulate(&g.s->cost, obj);
}

__global__ void merit(Model g, System s) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    double obj = 0.;
    if (k < s.size) {
        double a = s.price[k];
        obj = (k < g.s->packs ? 0. : exp(a)) - a;
    }
    accumulate(&g.s->cost, obj);
}

__global__ void residual(Model g, System s) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < s.size) {
        double x = fabs(s.rhs[k]);
        if (!isfinite(x)) {
            g.fail(14);
            return;
        }
        atomicMax(reinterpret_cast<unsigned long long *>(&g.s->error),
                  static_cast<unsigned long long>(__double_as_longlong(x)));
    }
}

__global__ void trial(Model g, System s, const int *info, double alpha) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k == 0 && (info[0] || info[1])) g.fail(15);
    if (k < s.size) s.price[k] = s.backup[k] + alpha * s.rhs[k];
}

// Solve the equality and moment conditions by a regularized dual
// Newton step with a line search on the convex log partition. The
// price vector is internal to this feasibility solve only.
inline bool realize(Model g, int size, int &steps, std::chrono::steady_clock::time_point start,
                    double limit) {
    Buffer<double> H(size_t(size) * size), d(size), price(size), backup(size), rhs(size);
    price.fill(size);
    System s{H.p, d.p, price.p, backup.p, size};
    ihpr_device::Handles h;
    h.init();
    Buffer<int> info(2);
    int bytes = 0;
    checked(cusolverDnDpotrf_bufferSize(h.dn, CUBLAS_FILL_MODE_LOWER, size, H.p, size, &bytes));
    Buffer<double> work(std::max(1, bytes));
    int nb = blocks(size), edges = blocks(g.n);
    auto get = [&]() {
        Report r;
        checked(cudaMemcpy(&r, g.s, sizeof r, cudaMemcpyDeviceToHost));
        return r;
    };
    const auto clock = [&] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    for (steps = 0; steps <= 40; steps++) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        if (clock() > limit) return false;
        H.fill(size_t(size) * size);
        checked(cudaMemset(&g.s->cost, 0, sizeof(double)));
        checked(cudaMemset(&g.s->error, 0, sizeof(double)));
        init_system<<<nb, nt>>>(g, s);
        statistics<<<edges, nt>>>(g, s, true);
        residual<<<nb, nt>>>(g, s);
        checked(cudaGetLastError());
        auto a = get();
        if (a.bad || !std::isfinite(a.cost)) return false;
        if (a.error < 1.e-9) return true;
        if (steps == 40) return false;
        checked(cudaMemcpyAsync(rhs.p, d.p, sizeof(double) * size, cudaMemcpyDeviceToDevice));
        checked(cudaMemcpyAsync(backup.p, price.p, sizeof(double) * size, cudaMemcpyDeviceToDevice));
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(h.dn, CUBLAS_FILL_MODE_LOWER, size, H.p, size, work.p, bytes, info.p); }));
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(h.dn, CUBLAS_FILL_MODE_LOWER, size, 1, H.p, size, d.p, size, info.p + 1); }));
        double dec = 0.;
        checked(cublasDdot(h.bl, size, d.p, 1, rhs.p, 1, &dec));
        if (!std::isfinite(dec) || dec < 0.) return false;
        for (int k = 0;; k++) {
            if (k >= 21 || clock() > limit) return false;
            double step = std::ldexp(1., -k);
            checked(cudaMemset(&g.s->cost, 0, sizeof(double)));
            trial<<<nb, nt>>>(g, s, info.p, step);
            merit<<<nb, nt>>>(g, s);
            statistics<<<edges, nt>>>(g, s, false);
            checked(cudaGetLastError());
            auto b = get();
            if (b.bad) return false;
            if (std::isfinite(b.cost) &&
                b.cost <= a.cost - .01 * step * dec + 1.e-12 * std::max(1., std::abs(a.cost)))
                break;
        }
    }
    return false;
}

inline bool plausible(const LP_info_cpu *lp) {
    // Sparse cap rows plus possibly many additional constraints.
    return lp && lp->A && lp->m >= lp->n && lp->n >= 8 && lp->n <= 1000000 && lp->m <= 5000000 &&
           lp->A->numElements >= 4LL * lp->n && lp->A->numElements < INT32_MAX - nt;
}

inline bool certify(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &summary,
                    double limit) {
    int n = raw.n, m = raw.m;
    if (!raw.A || !raw.A->rowPtr || !(tol > 0.) || !(limit > 0.)) return false;
    auto start = std::chrono::steady_clock::now();
    size_t available = 0, total = 0;
    checked(cudaMemGetInfo(&available, &total));
    if (112ULL * n + 40ULL * m + (size_t(1) << 29) > available) return false;
    Buffer<Report> state(1);
    Report a;
    checked(cudaMemcpy(state.p, &a, sizeof a, cudaMemcpyHostToDevice));
    Buffer<Edge> e(n);
    Buffer<Set> sets(m);
    Buffer<int> flag(m);
    Buffer<double> x(n), y(m), z(n);
    Model g{n,      m,   raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.c, raw.l, raw.u,  raw.AL,
            raw.AU, e.p, sets.p,        flag.p,          x.p,          y.p,   z.p,   state.p};
    columns<<<blocks(n), nt>>>(g);
    a = state.get();
    if (a.bad || a.t < 0) return false;
    classify<<<blocks(m), nt>>>(g);
    audit<<<blocks(n), nt>>>(g);
    a = state.get();
    if (a.bad || a.packs < 2 || a.packs > 2048 || a.total < 0 || !a.priced) return false;
    double volume = 0.;
    checked(cudaMemcpy(&volume, raw.AL + a.total, sizeof volume, cudaMemcpyDeviceToHost));
    if (2. * volume != a.packs) return false;
    local_rows<<<blocks(m), nt>>>(g);
    a = state.get();
    if (a.bad || !a.moments || a.packs + a.moments > 3072) return false;
    Buffer<Bound> best(a.packs);
    bounds<<<a.packs, nt>>>(g, best.p);
    choose<<<1, 1>>>(g, best.p, tol);
    a = state.get();
    if (a.bad || a.winner < 0) return false;
    edge_bounds<<<blocks(n), nt>>>(g);
    base_points<<<blocks(n), nt>>>(g);
    if (state.get().bad) return false;
    int steps = 0;
    bool ok = realize(g, a.packs + a.moments, steps, start, limit);
    a = state.get();
    if (!ok || a.bad) return false;
    const auto validation = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    summary = validation.summary;
    const bool valid = validation.summary.lifted.passes(tol);
    if (!valid) return false;
    ihpr_cert::publish(r, summary, x.p, y.p, z.p, n, m);
    return true;
}
} // namespace ihpr_packing
