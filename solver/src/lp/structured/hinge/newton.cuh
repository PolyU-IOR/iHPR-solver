#pragma once
#include "../common/point.cuh"
#include "model.cuh"
#include "../../presolve/row_sparsify_device.h"
#include <chrono>

namespace ihpr_hinge {
// A point stores both distances to avoid cancellation when a slope
// approaches the upper end of its interval. A missing upper bound has
// t = infinity, U = 0. The predictor and the signed hinge duals have
// opposite roles in the two fraction-to-the-boundary calculations.
struct Point {
    double p, t, L, U, dx, dL, dU, a, b;

    __device__ double price(double lo, double hi) const { return p < t ? lo + p : hi - t; }

    __device__ double diag() const { return L / p + U / t; }

    __device__ double corr() const { return a / p - b / t; }

    __device__ void center(double mu, bool second) {
        a = second ? mu - dx * dL : 0.;
        b = second && isfinite(t) ? mu + dx * dU : 0.;
    }

    __device__ double gap(double ax, double as) const {
        double g = (p + ax * dx) * (L + as * dL);
        return isfinite(t) ? g + (t - ax * dx) * (U + as * dU) : g;
    }

    __device__ bool move(double ax, double as) {
        p += ax * dx;
        t -= ax * dx;
        L += as * dL;
        U += as * dU;
        return p > 0. && t > 0. && L > 0. && isfinite(p) && isfinite(L) &&
               (isfinite(t) ? U > 0. && isfinite(U) : U == 0.);
    }
};

struct Stats {
    double rp, rd, mu, affine;

    __device__ double primal() const { return 1. / fmax(1., rp); }

    __device__ double dual() const { return 1. / fmax(1., rd); }

    __device__ double center(double den) const {
        double q = fmax(0., fmin(1., affine / mu));
        return (mu / den) * q * q * q;
    }
};

struct Fit {
    int k, m;
    double den;
    Point *predictor, *dual;
    double *coef, *image, *scale, *rhs, *dir, *H;
    Stats *stats;

    __device__ Point &y(int i, int j) const { return dual[slopes * i + j]; }
};

__device__ inline int leaf(int j) {
    return (j + 1) / 2;
}

__device__ inline double sign(int j) {
    return j != 0 && !(j & 1) ? -1. : 1.;
}

__device__ inline double price(const Observation &o, const Point &v, int j) {
    return v.price(j == 0 ? -o.cost[0] : 0., o.cost[leaf(j)]);
}

__global__ void regularize(double *H, int k, const Point *x) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= k) return;
    double &d = H[j * (k + 1)];
    d += 1.e-14 * fmax(1., d) + (x ? x[j].diag() : 0.);
}

__global__ void start_x(Layout g, Fit f, const int *info) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= f.k) return;
    double v = f.dir[j], u = g.pred[j].upper;
    if (info[0] || info[1] || !isfinite(v)) {
        g.fail(21);
        return;
    }
    double d = fmin(1.e-6, .25 * u);
    double x = fmin(u - d, fmax(d, v));
    f.predictor[j] = {x, u - x, 1.e-5, isfinite(u) ? 1.e-5 : 0.};
    f.coef[j] = x;
}

__global__ void start_y(Layout g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    const Observation &o = g.obs[i];
    double r = g.base[i] - f.image[i];
    for (int j = 0; j < 2 * o.count - 1; ++j) {
        int h = leaf(j);
        double q = sign(j) * r - o.cut[h], w = o.cost[h];
        f.y(i, j) = {j ? .05 * w : w, j ? .95 * w : w, fmax(-q, 0.) + 1.e-5, fmax(q, 0.) + 1.e-5};
    }
}

// Eliminate all slope components from the saddle equations. Accumulate
// one positive weight per observation, independent of its number of knots.
__global__ void rhs(Layout g, Fit f, bool second) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    const Observation &o = g.obs[i];
    double r = g.base[i] - f.image[i], h = 0., w = 0.;
    double mu = second ? f.stats->center(f.den) : 0.;
    for (int j = 0; j < 2 * o.count - 1; ++j) {
        Point &v = f.y(i, j);
        v.center(mu, second);
        double z = sign(j), q = z * r - o.cut[leaf(j)];
        double d = 1. / v.diag();
        w += d;
        h += z * (price(o, v, j) + d * (q + v.corr()));
    }
    f.rhs[i] = h;
    f.scale[i] = sqrt(w);
}

__global__ void scale(Layout g, Fit f, double *B) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < f.k * f.m) B[t] = g.D[t] * f.scale[t / f.k];
}

__global__ void rhs_bounds(Fit f, bool second) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= f.k) return;
    Point &v = f.predictor[j];
    v.center(second ? f.stats->center(f.den) : 0., second);
    f.dir[j] += v.corr();
}

__device__ inline void maximum(double *p, double v) {
    if (v > 0.)
        atomicMax(reinterpret_cast<unsigned long long *>(p),
                  static_cast<unsigned long long>(__double_as_longlong(v)));
}

__device__ inline void step(Point &v, double d, Layout g, Fit f, bool coef) {
    v.dx = d;
    v.dL = (v.a - v.L * d) / v.p - v.L;
    v.dU = isfinite(v.t) ? (v.b + v.U * d) / v.t - v.U : 0.;
    if (!isfinite(d) || !isfinite(v.dL) || !isfinite(v.dU)) {
        g.fail(22);
        return;
    }
    maximum(coef ? &f.stats->rp : &f.stats->rd, fmax(-d / v.p, d / v.t));
    maximum(coef ? &f.stats->rd : &f.stats->rp, fmax(-v.dL / v.L, isfinite(v.t) ? -v.dU / v.U : 0.));
}

// Recover the unregularized stationarity defect before the interval
// line search. The Gram product can be poorly conditioned at late stages.
// Solve its defect against the existing factors without changing the LP.
__global__ void refine(Layout g, Fit f, const double *dd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    const Observation &o = g.obs[i];
    double r = g.base[i] - f.image[i], defect = 0.;
    for (int j = 0; j < 2 * o.count - 1; ++j) {
        Point &v = f.y(i, j);
        double dy = ((sign(j) * r - o.cut[leaf(j)] + v.corr()) - sign(j) * dd[i]) / v.diag();
        defect += sign(j) * (price(o, v, j) + dy);
    }
    f.rhs[i] = defect;
}

__global__ void refine_bounds(Fit f, double *d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= f.k) return;
    Point &v = f.predictor[j];
    d[j] += v.corr() - v.diag() * f.dir[j];
}

__global__ void back(Layout g, Fit f, const double *dd, const int *info) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (info[0] || info[1]) {
        g.fail(23);
        return;
    }
    if (i < f.k) step(f.predictor[i], f.dir[i], g, f, true);
    if (i >= f.m) return;
    const Observation &o = g.obs[i];
    double r = g.base[i] - f.image[i];
    for (int j = 0; j < 2 * o.count - 1; ++j) {
        Point &v = f.y(i, j);
        double d = ((sign(j) * r - o.cut[leaf(j)] + v.corr()) - sign(j) * dd[i]) / v.diag();
        step(v, d, g, f, false);
    }
}

__global__ void complement(Layout g, Fit f, bool affine) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double ap = affine ? f.stats->primal() : 0., ad = affine ? f.stats->dual() : 0.;
    double c = i < f.k ? f.predictor[i].gap(ap, ad) : 0.;
    if (i < f.m)
        for (int j = 0; j < 2 * g.obs[i].count - 1; ++j)
            c += f.y(i, j).gap(ad, ap);
    for (int d = 16; d; d /= 2)
        c += __shfl_down_sync(0xffffffffu, c, d);
    if (!(threadIdx.x & 31)) atomicAdd(affine ? &f.stats->affine : &f.stats->mu, c);
}

__global__ void update(Layout g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double ap = .997 * f.stats->primal(), ad = .997 * f.stats->dual();
    if (i < f.k) {
        if (!f.predictor[i].move(ap, ad)) g.fail(24);
        f.coef[i] = f.predictor[i].p;
    }
    if (i < f.m)
        for (int j = 0; j < 2 * g.obs[i].count - 1; ++j)
            if (!f.y(i, j).move(ad, ap)) g.fail(25);
}

__global__ void recover(Layout g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < f.k) {
        Predictor p = g.pred[i];
        Point v = f.predictor[i];
        g.x[p.col] = v.p;
        g.z[p.copy] = v.L - v.U;
        if (p.copy != p.col) {
            g.x[p.copy] = v.p;
            Node &a = g.v[p.col];
            g.y[a.minus - 1] = fmax(0., v.U - v.L);
            g.y[a.reverse - 1] = fmax(0., v.L - v.U);
        }
    }
    if (i >= f.m) return;
    const Observation &o = g.obs[i];
    int j = o.pivot;
    Node &u = g.v[j];
    Node &a = g.v[u.copy - 1];
    Node &v = g.v[a.scaled - 1];
    double sum = 0.;
    for (int p = g.p[o.row]; p < g.p[o.row + 1]; ++p) {
        int col = g.j[p];
        if (col != j) sum += g.a[p] * f.coef[g.v[col].index - 1];
    }
    double r = g.b[o.row] - sum, t = a.rate * fabs(r);
    g.x[j] = r;
    g.x[u.copy - 1] = fabs(r);
    g.x[a.scaled - 1] = t;
    double h = price(o, f.y(i, 0), 0), charge = 0.;
    for (int l = 0; l < o.count; ++l) {
        double b = fabs(h);
        if (l) {
            double pos = price(o, f.y(i, 2 * l - 1), 2 * l - 1), neg = price(o, f.y(i, 2 * l), 2 * l);
            b = fmin(o.cost[l], pos + neg);
            h += pos - neg;
        }
        charge += b;
        g.x[o.leaf[l]] = fmax(t - o.cut[l], 0.);
        g.y[o.constraint[l]] = b;
        g.z[o.leaf[l]] = o.cost[l] - b;
    }
    g.y[o.row] = a.rate * h;
    g.y[u.minus - 1] = .5 * a.rate * fmax(0., charge + h);
    g.y[u.plus - 1] = .5 * a.rate * fmax(0., charge - h);
    g.y[v.equation - 1] = -charge;
}

inline bool plausible(const LP_info_cpu *a) {
    return a && a->A && a->n > 0 && a->n <= 300000 && a->m >= a->n && a->m <= 400000 &&
           a->A->numElements > 2LL * a->m && a->A->numElements < INT32_MAX - nt;
}

inline bool certify(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &summary,
                    double limit) {
    int n = raw.n, m = raw.m;
    if (!raw.A || !raw.A->rowPtr || !(tol > 0.) || !(limit > 0.)) return false;
    auto start = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    size_t free = 0, total = 0;
    checked(cudaMemGetInfo(&free, &total));
    if (free < (1ULL << 30)) return false;
    Buffer<Node> nodes(n);
    nodes.fill(n);
    Buffer<Report> report(1);
    report.fill(1);
    Layout g{n,     m,     raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.c,
             raw.l, raw.u, raw.AL,        raw.AU,          nodes.p,      report.p};
    incidence<<<blocks(m), nt>>>(g);
    auto q = report.get();
    if (q.bad || !q.obs) return false;
    local<<<blocks(m), nt>>>(g);
    identify<<<blocks(n), nt>>>(g);
    q = report.get();
    int k = q.k, N = q.obs;
    if (q.bad || k < 1 || k > 1536 || N < k || N > 120000 || N * 1LL * k > 12000000) return false;
    Buffer<Observation> obs(N);
    Buffer<Predictor> pred(k);
    Buffer<double> D(N * k), base(N), x(n), y(m), z(n);
    Buffer<int> info(2);
    D.fill(N * k);
    info.fill(2);
    g.D = D.p;
    g.base = base.p;
    g.obs = obs.p;
    g.pred = pred.p;
    g.x = x.p;
    g.y = y.p;
    g.z = z.p;
    vars<<<blocks(n), nt>>>(g);
    gather<<<blocks(m), nt>>>(g, k, N, info.p);
    q = report.get();
    if (q.bad || q.terms < N || info.get() != N || elapsed() >= limit) return false;
    Buffer<Point> predictors(k), dual(N * slopes);
    Buffer<Stats> stats(1);
    Buffer<double> coef(k), im(N), aux(N), dd(N), scalev(N), dir(k), H(k * k), B(N * k), correction(k);
    Fit f{k,
          N,
          double(2 * q.terms + k + q.finite),
          predictors.p,
          dual.p,
          coef.p,
          im.p,
          scalev.p,
          aux.p,
          dir.p,
          H.p,
          stats.p};
    ihpr_device::Handles h;
    h.init();
    int bytes = 0;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    checked(cusolverDnDpotrf_bufferSize(h.dn, lower, k, H.p, k, &bytes));
    Buffer<double> work(std::max(1, bytes));
    const double one = 1., zero = 0.;
    auto mul = [&](bool adjoint, const double *in, double *out) {
        checked(cublasDgemv(h.bl, adjoint ? CUBLAS_OP_N : CUBLAS_OP_T, k, N, &one, D.p, k, in, 1, &zero,
                            out, 1));
    };
    auto factor = [&](double *M, Point *b) {
        checked(cublasDsyrk(h.bl, lower, CUBLAS_OP_N, k, N, &one, M, k, &zero, H.p, k));
        regularize<<<blocks(k), nt>>>(H.p, k, b);
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(h.dn, lower, k, H.p, k, work.p, bytes, info.p); }));
    };
    auto solve = [&]() { checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(h.dn, lower, k, 1, H.p, k, dir.p, k, info.p + 1); })); };
    factor(D.p, nullptr);
    mul(true, base.p, dir.p);
    solve();
    start_x<<<blocks(k), nt>>>(g, f, info.p);
    if (report.get().bad) return false;
    mul(false, coef.p, im.p);
    int nb = blocks(N);
    start_y<<<nb, nt>>>(g, f);
    int count = 0;
    for (;; ++count) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        stats.fill(1);
        complement<<<nb, nt>>>(g, f, false);
        double mu = stats.get().mu / f.den;
        int code = report.get().bad;
        if (code || !std::isfinite(mu) || !(mu >= 0.) || count > 36 || elapsed() >= limit) {
            return false;
        }
        if (mu < 2.e-13) break;
        for (int pass = 0; pass < 2; pass++) {
            rhs<<<nb, nt>>>(g, f, pass != 0);
            if (pass == 0) {
                scale<<<blocks(N * k), nt>>>(g, f, B.p);
                factor(B.p, predictors.p);
            }
            mul(true, aux.p, dir.p);
            rhs_bounds<<<blocks(k), nt>>>(f, pass != 0);
            solve();
            mul(false, dir.p, dd.p);
            if (mu < 1.e-5) {
                refine<<<nb, nt>>>(g, f, dd.p);
                mul(true, aux.p, correction.p);
                refine_bounds<<<blocks(k), nt>>>(f, correction.p);
                checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(h.dn, lower, k, 1, H.p, k, correction.p, k, info.p + 1); }));
                checked(cublasDaxpy(h.bl, k, &one, correction.p, 1, dir.p, 1));
                mul(false, dir.p, dd.p);
            }
            checked(cudaMemset(&stats.p->rp, 0, 2 * sizeof(double)));
            back<<<nb, nt>>>(g, f, dd.p, info.p);
            if (pass == 0) complement<<<nb, nt>>>(g, f, true);
        }
        update<<<nb, nt>>>(g, f);
        mul(false, coef.p, im.p);
    }
    x.fill(n);
    y.fill(m);
    z.fill(n);
    recover<<<nb, nt>>>(g, f);
    checked(cudaGetLastError());
    const auto validation = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    summary = validation.summary;
    const bool valid = validation.summary.lifted.passes(tol);
    if (!valid) return false;
    ihpr_cert::publish(r, summary, x.p, y.p, z.p, n, m);
    return true;
}
} // namespace ihpr_hinge
