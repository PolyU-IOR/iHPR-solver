#pragma once
#include "bound_newton.cuh"
#include <math_constants.h>

namespace ihpr_newton {
// Safeguard the second-order correction in an infeasible-start Newton step.
// The two directions use the same linearization and the same factor.
struct Recipe {
    double ap[5], ad[5], mu[5];
    int take;
};

__device__ inline double share(int k) {
    return k == 0 ? 1. : (k == 1 ? .75 : (k == 2 ? .4 : (k == 3 ? .1 : 0.)));
}

__device__ inline double blend(double a, double b, double t) {
    return t == 1. ? b : (t == 0. ? a : fma(t, b - a, a));
}

__global__ void near_bounds(Box b, Work w) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= b.n + b.m) return;
    double l = b.lower(j), u = b.upper(j);
    bool L = isfinite(l) && l < u, U = isfinite(u) && l < u;
    double x = 0.;
    if (l == u)
        x = l;
    else if (L && U) {
        double mid = .5 * l + .5 * u;
        x = fmin(fmax(mid, u - .1), fmax(0., fmin(mid, l + .1)));
    } else if (L)
        x = fmax(0., l + .1);
    else if (U)
        x = fmin(0., u - .1);
    w.a.v[j] = x;
    double s = w.a.s[j] = L ? fmax(.1, x - l) : 1.;
    double t = w.a.t[j] = U ? fmax(.1, u - x) : 1.;
    w.a.p[j] = L ? 1. / fmax(1., s) + fmax(0., b.cost(j)) : 0.;
    w.a.r[j] = U ? 1. / fmax(1., t) + fmax(0., -b.cost(j)) : 0.;
}

template <bool Cost> __global__ void assess(int n, Point v, Point aff, Point target, Recipe *o) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double p = 0., r = 0., s = 1., t = 1.;
    double ps = 0., pt = 0., pp = 0., pr = 0., qs = 0., qt = 0., qp = 0., qr = 0.;
    if (j < n) {
        s = v.s[j];
        t = v.t[j];
        p = v.p[j];
        r = v.r[j];
        ps = aff.s[j];
        pt = aff.t[j];
        pp = aff.p[j];
        pr = aff.r[j];
        qs = target.s[j];
        qt = target.t[j];
        qp = target.p[j];
        qr = target.r[j];
    }
#pragma unroll
    for (int k = 0; k < 5; k++) {
        double f = share(k), ds = blend(ps, qs, f), dt = blend(pt, qt, f);
        double dp = blend(pp, qp, f), dr = blend(pr, qr, f);
        if (Cost) {
            double ap = 1. / fmax(1., o->ap[k] / .995), ad = 1. / fmax(1., o->ad[k] / .995);
            accumulate(fma(ap, ds, s) * fma(ad, dp, p) + fma(ap, dt, t) * fma(ad, dr, r), o->mu + k);
        } else {
            posmax(fmax(0., fmax(-ds / s, -dt / t)), o->ap + k);
            posmax(fmax(p > 0. ? -dp / p : 0., fmax(0., r > 0. ? -dr / r : 0.)), o->ad + k);
        }
    }
}

__global__ void choose(Recipe *o, Stats *st) {
    int best = 0;
    double score = CUDART_INF;
    for (int k = 0; k < 5; k++) {
        double ap = 1. / fmax(1., o->ap[k] / .995), ad = 1. / fmax(1., o->ad[k] / .995);
        double ratio = o->mu[k] / st->mu;
        double a = ratio + .6 * (1. - fmin(ap, ad)) + .2 * (2. - ap - ad);
        if (isfinite(a) && ratio >= 0. && a < score) {
            best = k;
            score = a;
        }
        if (!k && ratio >= 0. && ratio <= .6 && fmin(ap, ad) > .6) break;
    }
    if (!isfinite(score)) invalid(st, 32);
    o->take = best;
    st->primal = o->ap[best];
    st->dual = o->ad[best];
}

__global__ void combine_step(Box b, Work w, Point a, double *ay, Recipe *o) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.n + b.m) return;
    if (!o->take) return;
    double f = share(o->take);
    Point q = w.step;
    q.v[i] = blend(a.v[i], q.v[i], f);
    q.s[i] = blend(a.s[i], q.s[i], f);
    q.t[i] = blend(a.t[i], q.t[i], f);
    q.p[i] = blend(a.p[i], q.p[i], f);
    q.r[i] = blend(a.r[i], q.r[i], f);
    if (i < b.m) w.dy[i] = blend(ay[i], w.dy[i], f);
}

template <class Base> struct GuardedModel : Base {
    using Base::rho;
    using Base::delta;
    using Base::pat;
    using Base::allocate;
    using Base::size;
    using Base::b;
    using Base::w;
    using Base::metric;
    using Base::stats;
    using Base::fac;
    Buffer<double> extra;
    Buffer<Recipe> menu;
    Point affine{};
    double *ay = nullptr;

    bool setup(const LP_info_gpu &d, bool amd = false) {
        rho = delta = 1.e-6;
        if (!pat.build(d)) return false;
        allocate(d);
        extra.allocate(size_t(5) * size + b.m);
        menu.allocate(1);
        auto z = extra.p;
        affine = {z, z + size, z + 2 * size, z + 3 * size, z + 4 * size};
        ay = z + 5 * size;
        near_bounds<<<blocks(size), nt>>>(b, w);
        checked(cudaGetLastError());
        metric();
        if (stats.get().bad) return false;
        fac.setup(pat, w.dy, w.rhs, amd);
        return fac.analyze();
    }

    int update(bool first) {
        if (!first) {
            checked(cudaMemsetAsync(stats.p, 0, sizeof(Stats)));
            metric();
        }
        fac.factor(first);
        int flag = fac.info();
        if (flag) return flag;
        this->template solve<false>();
        predict_gap<<<blocks(size), nt>>>(b, w, stats.p);
        // Point arrays were allocated consecutively in Bounded::allocate.
        checked(cudaMemcpyAsync(affine.v, w.step.v, sizeof(double) * 5 * size, cudaMemcpyDeviceToDevice));
        checked(cudaMemcpyAsync(ay, w.dy, sizeof(double) * b.m, cudaMemcpyDeviceToDevice));
        center<<<1, 1>>>(stats.p);
        checked(cudaGetLastError());
        this->template solve<true>();
        checked(cudaMemsetAsync(menu.p, 0, sizeof(Recipe)));
        assess<false><<<blocks(size), nt>>>(size, w.a, affine, w.step, menu.p);
        assess<true><<<blocks(size), nt>>>(size, w.a, affine, w.step, menu.p);
        choose<<<1, 1>>>(menu.p, stats.p);
        combine_step<<<blocks(size), nt>>>(b, w, affine, ay, menu.p);
        advance<<<blocks(size), nt>>>(b, w, stats.p);
        checked(cudaGetLastError());
        return -stats.get().bad;
    }
};

using Guarded = GuardedModel<Bounded>;
} // namespace ihpr_newton
