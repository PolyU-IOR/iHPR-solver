#pragma once
#include "sparse_newton.cuh"

namespace ihpr_ray {
using ihpr_device::checked;
using ihpr_device::Buffer;
using ihpr_device::nt;
using ihpr_device::blocks;
namespace ds = ihpr_newton::dss;

struct Limits {
    int bad, positive, free, bounded;
    unsigned long long top, rhs;
};

struct Pt {
    double *x, *z, *y;
};

struct Moment {
    double first, second, cross, ax, az;
};

struct Stats {
    double mu, center, mix, ap, ad;
    int bad;
};

struct Model {
    sparseMatrix a, at;
    const double *c, *l, *b;
    int m, n, active;
    double unit, target, rho, delta;
    Pt p, aff, corr;
    double *w, *rd, *rhs, *dy;
    Stats *s;
    Moment *partial;

    __device__ double dot(int j, const double *v) const {
        double r = 0.;
        for (int k = at.rowPtr[j]; k < at.rowPtr[j + 1]; ++k)
            r = fma(at.value[k], v[at.colIndex[k]], r);
        return r;
    }

    __device__ double penalty(int j) const { return s->center - aff.x[j] * aff.z[j]; }
};

__global__ void screen(ihpr_newton::Box a, Limits *h) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.m) {
        double v = a.b[i];
        if (v != a.h[i] || !isfinite(v)) {
            atomicMax(&h->bad, 1);
            return;
        }
        if (v != 0.) atomicMax(&h->rhs, (unsigned long long)__double_as_longlong(fabs(v)));
    }
    if (i >= a.n) return;
    bool ray = a.l[i] == 0.;
    double c = a.c[i];
    if (a.u[i] != INFINITY || (!ray && a.l[i] != -INFINITY) || !isfinite(c) || c < 0. ||
        (!ray && c != 0.)) {
        atomicMax(&h->bad, 2);
        return;
    }
    if (c > 0.) {
        atomicMax(&h->top, (unsigned long long)__double_as_longlong(c));
        atomicAdd(&h->positive, 1);
    }
    if (ray)
        atomicAdd(&h->bounded, 1);
    else
        atomicAdd(&h->free, 1);
}

__global__ void seed(Model r, double initial) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < r.m) {
        r.p.y[j] = 0.;
        r.w[r.n + j] = r.delta;
    }
    if (j < r.n) {
        bool ray = r.l[j] == 0.;
        r.p.x[j] = ray ? initial : 0.;
        r.p.z[j] = ray ? fmax(.25, r.c[j] / r.unit) : 0.;
    }
}

__global__ void metric(Model r) {
    int j = blockIdx.x * nt + threadIdx.x;
    double gap = 0.;
    if (j < r.n) {
        bool ray = r.l[j] == 0.;
        double x = r.p.x[j], z = r.p.z[j];
        if (!isfinite(x + z) || (ray && (!(x > 0.) || !(z > 0.)))) atomicMax(&r.s->bad, 3);
        gap = x * z;
        r.w[j] = 1. / (r.rho + (ray ? z / x : 0.));
        r.rd[j] = r.dot(j, r.p.y) - r.c[j] / r.unit;
    }
    ihpr_newton::accumulate(gap, &r.s->mu);
}

template <bool Corrector> __global__ void residual(Model r) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= r.m) return;
    int lane = threadIdx.x & 31;
    double v = 0.;
    for (int k = r.a.rowPtr[i] + lane; k < r.a.rowPtr[i + 1]; k += 32) {
        int j = r.a.colIndex[k];
        double u = r.rd[j];
        if (Corrector && r.l[j] == 0.) u += r.penalty(j) / r.p.x[j];
        v = fma(r.a.value[k], fma(r.w[j], u, r.p.x[j]), v);
    }
    for (int k = 16; k; k /= 2)
        v += __shfl_down_sync(0xffffffff, v, k);
    if (!lane) r.rhs[i] = r.b[i] * r.target - v;
}

template <bool Corrector> __global__ void recover(Model r) {
    int j = blockIdx.x * nt + threadIdx.x;
    auto d = Corrector ? r.corr : r.aff;
    if (j < r.m) d.y[j] = r.dy[j];
    if (j >= r.n) return;
    bool ray = r.l[j] == 0.;
    double x = r.p.x[j], z = r.p.z[j], a = Corrector && ray ? r.penalty(j) : 0.;
    double dx = r.w[j] * (r.rd[j] + (ray ? a / x : 0.) + r.dot(j, r.dy));
    double dz = ray ? (a - z * dx) / x - z : 0.;
    if (!isfinite(dx + dz)) atomicMax(&r.s->bad, 4);
    d.x[j] = dx;
    d.z[j] = dz;
}

__device__ inline double blend(int k) {
    return k == 0 ? 1. : k == 1 ? .75 : k == 2 ? .4 : k == 3 ? .1 : 0.;
}

__device__ inline Moment combine(Moment a, Moment b) {
    return {a.first + b.first, a.second + b.second, a.cross + b.cross, fmax(a.ax, b.ax), fmax(a.az, b.az)};
}

__device__ inline Moment reduce(Moment v) {
    __shared__ Moment row[nt];
    int t = threadIdx.x;
    row[t] = v;
    __syncthreads();
    for (int d = nt / 2; d; d /= 2) {
        if (t < d) row[t] = combine(row[t], row[t + d]);
        __syncthreads();
    }
    return row[0];
}

template <bool Corrector> __global__ void estimate(Model r) {
    int j = blockIdx.x * nt + threadIdx.x, k = blockIdx.y;
    Moment a{};
    if (j < r.n && r.l[j] == 0.) {
        double x = r.p.x[j], z = r.p.z[j];
        double dx = r.aff.x[j], dz = r.aff.z[j];
        if (Corrector) {
            dx += blend(k) * (r.corr.x[j] - dx);
            dz += blend(k) * (r.corr.z[j] - dz);
        }
        a = {z * dx, x * dz, dx * dz, -dx / x, -dz / z};
    }
    auto value = reduce(a);
    if (!threadIdx.x) r.partial[k * gridDim.x + blockIdx.x] = value;
}

template <bool Corrector> __global__ void choose(Model r, int size) {
    double best = INFINITY;
    for (int k = 0; k < (Corrector ? 5 : 1); k++) {
        Moment v{};
        for (int j = threadIdx.x; j < size; j += nt)
            v = combine(v, r.partial[k * size + j]);
        v = reduce(v);
        __syncthreads();
        if (!threadIdx.x) {
            double safe = Corrector ? .995 : 1.;
            double x = fmin(1., safe / fmax(1.e-30, v.ax)), z = fmin(1., safe / fmax(1.e-30, v.az));
            double ratio = 1. + (x * v.first + z * v.second + x * z * v.cross) / r.s->mu;
            if (!isfinite(ratio) || !(r.s->mu > 0.)) r.s->bad = 5;
            if (!Corrector) {
                ratio = fmin(1., fmax(0., ratio));
                r.s->center = r.s->mu * ratio * ratio * ratio / r.active;
            } else {
                double merit = ratio + .6 * (1. - fmin(x, z)) + .2 * (2. - x - z);
                if (merit < best) {
                    best = merit;
                    r.s->ap = x;
                    r.s->ad = z;
                    r.s->mix = blend(k);
                }
            }
        }
    }
}

__global__ void advance(Model r) {
    int j = blockIdx.x * nt + threadIdx.x;
    double t = r.s->mix;
    if (j < r.m) r.p.y[j] += r.s->ad * (r.aff.y[j] + t * (r.corr.y[j] - r.aff.y[j]));
    if (j >= r.n) return;
    r.p.x[j] += r.s->ap * (r.aff.x[j] + t * (r.corr.x[j] - r.aff.x[j]));
    r.p.z[j] += r.s->ad * (r.aff.z[j] + t * (r.corr.z[j] - r.aff.z[j]));
}

__global__ void point(Model r, double *x, double *y, double *z) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < r.m) y[j] = r.unit * r.p.y[j];
    if (j < r.n) {
        x[j] = r.p.x[j] / r.target;
        z[j] = r.unit * r.p.z[j];
    }
}

struct Engine {
    ihpr_newton::WorkingCopy copy;
    ds::Pattern pat;
    Buffer<double> xyz, metric_buf, station, rhs, dy;
    Buffer<Stats> stats;
    Buffer<Moment> partial;
    ds::Factor factor;
    Model r{};

    bool init(const LP_info_gpu &raw) {
        int m = raw.m, n = raw.n;
        if (m < 1 || m > 160000 || n < 8LL * m || n > 4000000 || raw.obj_constant != 0. || !raw.A ||
            raw.A->numElements <= 0 || raw.A->numElements > 8LL * n)
            return false;
        Buffer<Limits> lim(1);
        lim.zero_async(1);
        ihpr_newton::Box b{raw.l, raw.u, raw.AL, raw.AU, raw.c, n, m};
        screen<<<blocks(n), nt>>>(b, lim.p);
        auto q = lim.get();
        if (q.bad || q.bounded + q.free != n || !q.free || q.positive < n / 2 || !q.top || !q.rhs)
            return false;
        static_assert(sizeof(double) == sizeof(q.top));
        double top, norm;
        std::memcpy(&top, &q.top, sizeof(double));
        std::memcpy(&norm, &q.rhs, sizeof(double));
        double target = 1.e4 / norm;
        if (!std::isfinite(target) || !(target > 0.)) return false;
        if (!copy.copy(raw) || !pat.build(copy.d)) return false;
        const auto &d = copy.d;
        size_t len = 2 * n + m;
        xyz.allocate(3 * len);
        metric_buf.allocate(m + n);
        station.allocate(n);
        rhs.allocate(m);
        dy.allocate(m);
        stats.allocate(1);
        partial.allocate(5 * blocks(n));
        auto pt = [&](size_t k) -> Pt {
            auto p = xyz.p + len * k;
            return {p, p + n, p + 2 * n};
        };
        r = {*d.A,      *d.AT,        d.c,       d.l,   d.AL,  m,       n,
             q.bounded, top,          target,    2.e-6, 2.e-7, pt(0),   pt(1),
             pt(2),     metric_buf.p, station.p, rhs.p, dy.p,  stats.p, partial.p};
        seed<<<blocks(n), nt>>>(r, .025);
        pat.values.zero_async(pat.nnz);
        // Use nested dissection for the sparse ray normal equations.
        factor.setup(pat, r.dy, r.rhs, false);
        return factor.analyze();
    }

    template <bool Corrector> void direction() {
        residual<Corrector><<<blocks(r.m * 32), nt>>>(r);
        factor.solve();
        int count = blocks(r.n);
        recover<Corrector><<<count, nt>>>(r);
        estimate<Corrector><<<dim3(count, Corrector ? 5 : 1), nt>>>(r);
        choose<Corrector><<<1, nt>>>(r, count);
    }

    bool iterate(bool first) {
        stats.zero_async(1);
        metric<<<blocks(r.n), nt>>>(r);
        pat.update(r.w);
        factor.factor(first);
        if (factor.info()) return false;
        direction<false>();
        direction<true>();
        advance<<<blocks(r.n), nt>>>(r);
        checked(cudaGetLastError());
        return !stats.get().bad;
    }

    void recover_point(double *x, double *y, double *z) {
        point<<<blocks(r.n), nt>>>(r, x, y, z);
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_ray
