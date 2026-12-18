#pragma once
#include "matrix.cuh"
#include "../newton/forest_sparse.cuh"

namespace ihpr_star::branching::fractional {
// A slack for every link/capacity inequality is implicit in both matvecs.
struct Vec {
    double *x, *z, *y;
};

struct Step {
    double px, pz, comp;
};

struct Test {
    double pg, dg, cost, dual, comp, center;
    Step r[4];
    int bad;
};

struct Workspace {
    Data a;
    Vec now, aff, cor;
    double *h, *g, *w, *rhs, *sol, *u;
    double prox, rho, penalty;
    const double *anchor;
    Test *q;
    int n;

    __device__ double reg(int i) const { return i >= a.p.eq && i < a.p.eq + a.p.caps ? prox : 0.; }

    __device__ double row(int i, const double *x) const {
        auto b = a.a;
        double v = i < a.p.eq ? 0. : x[a.p.n + i - a.p.eq];
        for (int k = b.rowPtr[i]; k < b.rowPtr[i + 1]; k++)
            v += b.value[k] * x[b.colIndex[k]];
        return v;
    }

    __device__ double col(int j, const double *y) const {
        if (j >= a.p.n) return y[j - a.p.n + a.p.eq];
        auto b = a.at;
        double v = 0.;
        for (int k = b.rowPtr[j]; k < b.rowPtr[j + 1]; k++)
            v += b.value[k] * y[b.colIndex[k]];
        return v;
    }

    __device__ double coef(int j) const { return j < a.p.n ? a.c[j] : 0.; }

    __device__ double metric(int j) const {
        return 1. / (rho + now.z[j] / now.x[j] + (j < a.p.n ? penalty : 0.));
    }
};

__device__ inline void sum_warp(double v, double *out) {
    for (int d = 16; d; d /= 2)
        v += __shfl_down_sync(0xffffffffu, v, d);
    if (!(threadIdx.x & 31)) atomicAdd(out, v);
}

__device__ inline void peak_warp(double v, double *out) {
    for (int d = 16; d; d /= 2)
        v = fmax(v, __shfl_down_sync(0xffffffffu, v, d));
    if (!(threadIdx.x & 31) && v > 0.)
        atomicMax(reinterpret_cast<Word *>(out), Word(__double_as_longlong(v)));
}

__global__ void start(Workspace w, double floor) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < w.a.p.m) w.now.y[j] = 0.;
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
    w.now.z[j] = fmax(w.coef(j), .1 / (1. + fmax(0., x)));
    w.now.x[j] = fmax(x, floor);
}

__global__ void measures(Workspace w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double pc = 0., dc = 0., pr = 0., dr = 0., gap = 0.;
    auto p = w.a.p;
    if (i < w.n) {
        double x = w.now.x[i], z = w.now.z[i], c = w.coef(i);
        if (!(x > 0. && z > 0. && isfinite(x) && isfinite(z))) atomicMax(&w.q->bad, 1);
        gap = x * z;
        pc = c * x;
        w.g[i] = w.col(i, w.now.y) - c;
        if (w.penalty > 0. && i < p.n) w.g[i] -= w.penalty * (x - w.anchor[i]);
        dr = w.g[i] + z;
        if (i < p.n) w.w[i] = w.metric(i);
    }
    if (i < p.m) {
        double y = w.now.y[i], b = w.a.b[i], r = w.reg(i);
        dc = y * b;
        pr = b - w.row(i, w.now.x) - r * (y - w.a.ref[i]);
        w.h[i] = pr;
        w.w[p.n + i] = w.rho + r + (i >= p.eq ? w.metric(p.n + i - p.eq) : 0.);
    }
    sum_warp(pc, &w.q->cost);
    sum_warp(dc, &w.q->dual);
    sum_warp(pr * pr, &w.q->pg);
    sum_warp(dr * dr, &w.q->dg);
    sum_warp(gap, &w.q->comp);
}

template <bool Corr> __device__ inline double target(Workspace w, int j) {
    return Corr ? w.q->center - w.aff.x[j] * w.aff.z[j] : 0.;
}

template <bool Corr> __global__ void prep(Workspace w) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < w.n) w.u[j] = w.metric(j) * (w.g[j] + target<Corr>(w, j) / w.now.x[j]);
}

__global__ void normal_rhs(Workspace w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < w.a.p.m) w.rhs[i] = w.h[i] - w.row(i, w.u);
}

template <bool Corr> __global__ void finish(Workspace w, Vec d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < w.a.p.m) d.y[j] = w.sol[j];
    if (j >= w.n) return;
    double dx = w.u[j] + w.metric(j) * w.col(j, w.sol);
    d.x[j] = dx;
    d.z[j] = (target<Corr>(w, j) - w.now.z[j] * dx) / w.now.x[j] - w.now.z[j];
}

__device__ inline double blend(int k) {
    return k == 0 ? 1. : (k == 1 ? .7 : (k == 2 ? .25 : 0.));
}

template <bool Corr> __device__ inline double dir(const double *a, const double *b, int j, int k) {
    return Corr ? a[j] + blend(k) * (b[j] - a[j]) : a[j];
}

template <bool Corr, bool Comp> __global__ void fraction(Workspace w) {
    int j = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    double a = 0., b = 0., v = 0.;
    auto r = w.q->r + k;
    if (j < w.n) {
        double x = w.now.x[j], z = w.now.z[j];
        double dx = dir<Corr>(w.aff.x, w.cor.x, j, k), dz = dir<Corr>(w.aff.z, w.cor.z, j, k);
        if (Comp) {
            double s = Corr ? .995 : 1.;
            double ap = fmin(1., s / fmax(r->px, 1.e-16)), ad = fmin(1., s / fmax(r->pz, 1.e-16));
            v = (x + ap * dx) * (z + ad * dz);
        } else {
            a = fmax(0., -dx / x);
            b = fmax(0., -dz / z);
        }
    }
    if (Comp)
        sum_warp(v, &r->comp);
    else {
        peak_warp(a, &r->px);
        peak_warp(b, &r->pz);
    }
}

__global__ void center(Workspace w) {
    double t = fmin(1., fmax(0., w.q->r[0].comp / w.q->comp));
    w.q->center = w.q->comp * t * t * t / w.n;
    w.q->r[0] = {};
}

__global__ void move(Workspace w) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double best = CUDART_INF, ap = 0., ad = 0.;
    int k = 0;
    for (int i = 0; i < 4; i++) {
        auto r = w.q->r[i];
        double p = fmin(1., .995 / fmax(1.e-16, r.px)), d = fmin(1., .995 / fmax(1.e-16, r.pz));
        double value = r.comp / w.q->comp + .6 * (1. - fmin(p, d)) + .2 * (2. - p - d);
        if (value < best) {
            best = value;
            ap = p;
            ad = d;
            k = i;
        }
        if (value < .55 && fmin(p, d) > .5) break;
    }
    if (j < w.n) {
        w.now.x[j] += ap * dir<true>(w.aff.x, w.cor.x, j, k);
        w.now.z[j] += ad * dir<true>(w.aff.z, w.cor.z, j, k);
    }
    if (j < w.a.p.m) w.now.y[j] += ad * dir<true>(w.aff.y, w.cor.y, j, k);
}

struct Solver {
    Buffer<double> storage;
    Buffer<Test> status;
    ihpr_newton::dss::Pattern pat;
    ihpr_newton::forest::Hybrid factor;
    Workspace w{};
    Test t{};
    int iter = 0, grid = 0;

    bool init(Matrix &A, double gamma, bool amd = false) {
        if (!A.pattern(pat)) return false;
        int m = pat.m, n = pat.n, k = n + m - A.t.p.eq;
        grid = blocks(std::max(m, k));
        w.n = k;
        w.a = A.t;
        storage.allocate(size_t(8) * k + 7 * m + n);
        status.allocate(1);
        double *z = storage.p;
        auto take = [&](int size) {
            auto p = z;
            z += size;
            return p;
        };
        auto place = [&]() { return Vec{take(k), take(k), take(m)}; };
        w.now = place();
        w.aff = place();
        w.cor = place();
        w.g = take(k);
        w.u = take(k);
        w.h = take(m);
        w.w = take(m + n);
        w.rhs = take(m);
        w.sol = take(m);
        w.prox = gamma;
        w.rho = 2.e-7;
        w.q = status.p;
        factor.setup(pat, w.sol, w.rhs, amd);
        start<<<grid, nt>>>(w, .004);
        return factor.analyze();
    }

    template <bool Corr> void direction(Vec d) {
        prep<Corr><<<grid, nt>>>(w);
        normal_rhs<<<grid, nt>>>(w);
        factor.solve();
        finish<Corr><<<grid, nt>>>(w, d);
        dim3 set(grid, Corr ? 4 : 1);
        fraction<Corr, false><<<set, nt>>>(w);
        fraction<Corr, true><<<set, nt>>>(w);
        if (!Corr) center<<<1, 1>>>(w);
    }

    bool run(int limit, double tol) {
        for (iter = 0; iter <= limit; iter++) {
            ihpr_time::Span iteration_time(ihpr_time::Interior);
            status.fill_all();
            measures<<<grid, nt>>>(w);
            checked(cudaGetLastError());
            t = status.get();
            double r = fmax(fmax(sqrt(t.pg), sqrt(t.dg)), 10. * t.comp / w.n);
            if (t.bad || !std::isfinite(t.pg + t.dg + t.comp + t.cost + t.dual)) return false;
            if (r < tol) return true;
            if (iter == limit) return false;
            pat.update(w.w);
            factor.factor(iter == 0);
            if (factor.info()) return false;
            direction<false>(w.aff);
            direction<true>(w.cor);
            move<<<grid, nt>>>(w);
        }
        return false;
    }
};
} // namespace ihpr_star::branching::fractional
