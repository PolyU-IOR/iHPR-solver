#pragma once
#include "restrict.cuh"

namespace ihpr_transit::interior {
using namespace ihpr_transit::restriction;
constexpr double regularizer = 5.e-6, interior = .017;

struct Direction {
    double *u, *v;
};

struct Ratio {
    double primal, dual, frac, blend;
};

struct Quality {
    double mu, error, cost, total, center;
    int bad;
};

struct Work {
    Operator a;
    Index p;
    Direction point, aff, cor;
    double *res, *weight, *right, *solution, *adjust;
    Ratio *ratios;
    Quality *q;

    __device__ bool free_pair(int j) const { return j >= p.n && a.free_row(p.y[j - p.n]); }

    __device__ int count() const { return p.n + p.m; }
};

__global__ void start(Work w, State full) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= w.count()) return;
    if (j < w.p.n) {
        int i = w.p.x[j];
        w.point.u[j] = fmax(interior, full.x[i]);
        w.point.v[j] = fmax(interior, full.p[i] - w.a.c[i]);
    } else {
        int i = w.p.y[j - w.p.n];
        bool eq = w.a.free_row(i);
        w.point.u[j] = eq ? 0. : fmax(interior, 1. - full.d[i]);
        w.point.v[j] = eq ? full.y[i] : fmax(interior, full.y[i]);
    }
}

__global__ void save(Work w, State full) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= w.count()) return;
    if (j < w.p.n)
        full.x[w.p.x[j]] = w.point.u[j];
    else
        full.y[w.p.y[j - w.p.n]] = w.point.v[j];
}

// All reductions are over an active restriction only, usually a few
// thousand pairs. Keep trial line searches and centering on the device.
template <bool Max> __device__ inline double reduce(double t, double *buf) {
    int j = threadIdx.x;
    for (int k = 16; k; k >>= 1) {
        double v = __shfl_xor_sync(0xffffffffu, t, k);
        t = Max ? fmax(v, t) : v + t;
    }
    if (!(j & 31)) buf[j / 32] = t;
    __syncthreads();
    t = j % 32 < nt / 32 ? buf[j % 32] : 0.;
    __syncthreads();
    for (int k = nt / 64; k; k >>= 1) {
        double v = __shfl_xor_sync(0xffffffffu, t, k);
        t = Max ? fmax(v, t) : v + t;
    }
    return __shfl_sync(0xffffffffu, t, 0);
}

__global__ void residual(Work w) {
    __shared__ double buf[nt / 32];
    double gap = 0., cost = 0., err = 0., cnt = 0., bad = 0.;
    int n = w.p.n, m = w.p.m;
    for (int j = threadIdx.x; j < w.count(); j += nt) {
        double t = w.res[j], u = w.point.u[j], v = w.point.v[j];
        bool free = w.free_pair(j);
        if (!isfinite(u) || !isfinite(v) || !isfinite(t) || (!free && (u <= 0. || v <= 0.))) bad = 1.;
        if (j < n) {
            double c = w.a.c[w.p.x[j]];
            cost += u * c;
            w.weight[m + j] = v / u + regularizer;
            w.res[j] = t - c;
            err = fmax(err, fabs(t - c - v));
        } else {
            w.weight[j - n] = free ? 1. / regularizer : 1. / (u / v + regularizer);
            w.res[j] = 1. - t - u;
            err = fmax(err, fabs(w.res[j]));
        }
        if (!free) {
            cnt += 1.;
            gap += u * v;
        }
    }
    bad = reduce<true>(bad, buf);
    err = reduce<true>(err, buf);
    gap = reduce<false>(gap, buf);
    cost = reduce<false>(cost, buf);
    cnt = reduce<false>(cnt, buf);
    if (!threadIdx.x) {
        err = fmax(err, gap / (1. + fabs(cost)));
        *w.q = {gap / cnt, err, cost,
                gap,       0.,  int(bad || !isfinite(err) || !isfinite(cost) || !isfinite(gap))};
    }
}

template <bool Correct> __device__ inline double target(Work w, int j) {
    return Correct ? w.q->center - w.aff.u[j] * w.aff.v[j] : 0.;
}

template <bool Correct> __global__ void prepare(Work w) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= w.count()) return;
    double b = -w.res[j];
    if (j < w.p.n)
        b += target<Correct>(w, j) / w.point.u[j];
    else {
        if (!w.free_pair(j)) b += target<Correct>(w, j) / w.point.v[j] - w.point.u[j];
        b *= w.weight[j - w.p.n];
    }
    w.right[j] = b;
}

template <bool Correct> __global__ void finish(Work w, Direction v) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= w.count()) return;
    if (j < w.p.n) {
        v.u[j] = w.solution[j];
        v.v[j] = (target<Correct>(w, j) - w.point.v[j] * w.solution[j]) / w.point.u[j] - w.point.v[j];
    } else {
        int i = j - w.p.n;
        v.v[j] = w.right[j] + w.weight[i] * w.adjust[i];
        v.u[j] = w.free_pair(j)
                     ? 0.
                     : (target<Correct>(w, j) - w.point.u[j] * v.v[j]) / w.point.v[j] - w.point.u[j];
    }
}

template <bool Correct> __device__ inline double mix(double a, const double *b, int j, double frac) {
    return Correct ? a + frac * (b[j] - a) : a;
}

template <bool Correct> __global__ void search(Work w) {
    __shared__ double buf[nt / 32];
    constexpr double frac[5] = {1., .75, .4, .1, 0.};
    double q = frac[blockIdx.x], h = 0., t = 0., r = 0.;
    for (int j = threadIdx.x; j < w.count(); j += nt) {
        if (w.free_pair(j)) continue;
        double du = mix<Correct>(w.aff.u[j], w.cor.u, j, q);
        double dv = mix<Correct>(w.aff.v[j], w.cor.v, j, q);
        h = fmax(h, -du / w.point.u[j]);
        t = fmax(t, -dv / w.point.v[j]);
    }
    double safe = Correct ? .995 : 1.;
    h = fmin(1., safe / fmax(1.e-30, reduce<true>(h, buf)));
    t = fmin(1., safe / fmax(1.e-30, reduce<true>(t, buf)));
    for (int j = threadIdx.x; j < w.count(); j += nt) {
        if (w.free_pair(j)) continue;
        double u = w.point.u[j] + h * mix<Correct>(w.aff.u[j], w.cor.u, j, q);
        double v = w.point.v[j] + t * mix<Correct>(w.aff.v[j], w.cor.v, j, q);
        r += u * v;
    }
    r = reduce<false>(r, buf) / w.q->total;
    if (!threadIdx.x) {
        if (Correct)
            w.ratios[blockIdx.x] = {h, t, r + .8 * (1. - fmin(h, t)), q};
        else {
            double a = fmin(1., fmax(0., r));
            w.q->center = w.q->mu * a * a * a;
        }
    }
}

__global__ void move(Work w) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= w.count()) return;
    Ratio r = w.ratios[0];
    for (int k = 1; k < 5; k++)
        if (w.ratios[k].frac < r.frac) r = w.ratios[k];
    w.point.u[j] += r.primal * mix<true>(w.aff.u[j], w.cor.u, j, r.blend);
    w.point.v[j] += r.dual * mix<true>(w.aff.v[j], w.cor.v, j, r.blend);
}

struct Newton {
    Work w{};
    Quality h{};
    int steps = 0;
    Buffer<double> space;
    Buffer<Ratio> ratios;
    Buffer<Quality> current;
    ihpr_newton::Factor factor;

    void mult(bool transpose, const double *x, double *y, double scale = 1., double beta = 0.) {
        int n = w.p.n, m = w.p.m;
        checked(cublasDgemv(factor.blas, transpose ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, &scale, factor.p->a.p,
                            n, x, 1, &beta, y, 1));
    }

    template <bool Correct> void direction(Direction v) {
        int size = w.p.n + w.p.m;
        prepare<Correct><<<blocks(size), nt>>>(w);
        mult(false, w.right + w.p.n, w.right, -1., 1.);
        factor.solve();
        mult(true, w.solution, w.adjust);
        finish<Correct><<<blocks(size), nt>>>(w, v);
        search<Correct><<<Correct ? 5 : 1, nt>>>(w);
    }

    bool run(Pilot &pilot, Block &b, int limit = 60) {
        int n = b.p.n, m = b.p.m, k = n + m;
        space.allocate(10 * k);
        ratios.allocate(5);
        current.allocate(1);
        auto z = space.p;
        w = {pilot.a,
             b.p,
             {z, z + k},
             {z + 2 * k, z + 3 * k},
             {z + 4 * k, z + 5 * k},
             z + 6 * k,
             z + 7 * k,
             z + 8 * k,
             z + 9 * k,
             z + 9 * k + n,
             ratios.p,
             current.p};
        factor.setup(b.pat, w.solution, w.right, true);
        start<<<blocks(k), nt>>>(w, pilot.s);
        for (steps = 0; steps <= limit; steps++) {
            ihpr_time::Span iteration_time(ihpr_time::Interior);
            mult(false, w.point.v + n, w.res);
            mult(true, w.point.u, w.res + n);
            residual<<<1, nt>>>(w);
            checked(cudaGetLastError());
            h = current.get();
            if (h.bad) return false;
            if (h.error < 3.e-8 || steps == limit) break;
            b.pat.update(w.weight);
            factor.factor(true);
            if (factor.info()) return false;
            direction<false>(w.aff);
            direction<true>(w.cor);
            move<<<blocks(k), nt>>>(w);
        }
        if (h.error > 3.e-7) return false;
        save<<<blocks(k), nt>>>(w, pilot.s);
        checked(cudaGetLastError());
        return pilot.assess(-1.e-6, -1.e-7);
    }
};
} // namespace ihpr_transit::interior
