#pragma once
#include "../common/point.cuh"
#include "model.cuh"

namespace ihpr_marginal {
// r = D*x - offset. Maximize z*r over one interval, with optional
// second nonpositive slope enforcing the finite lower bound.
// Store both distances to the ends. A zero distance denotes an absent
// bound only when initialized that way.
struct Segment {
    double p, q, a, b, d, da, db, corr;

    __device__ double value(double w) const { return (!p || (q && q < p)) ? w - q : p - w; }

    __device__ double inverse() const { return 1. / ((p ? a / p : 0.) + (q ? b / q : 0.)); }

    __device__ double gap(double sx = 0., double sz = 0.) const {
        return (p ? (p + sz * d) * (a + sx * da) : 0.) + (q ? (q - sz * d) * (b + sx * db) : 0.);
    }

    __device__ void direction(double r, double center, bool second) {
        double ca = second ? center - d * da : 0., cb = second ? center + d * db : 0.;
        corr = r + (p ? ca / p : 0.) - (q ? cb / q : 0.);
        da = p ? ca / p : 0.;
        db = q ? cb / q : 0.;
    }

    __device__ void back(double change, double &px, double &pz) {
        d = (corr + change) * inverse();
        if (p) {
            da -= a * d / p + a;
            px = fmax(px, -da / a);
            pz = fmax(pz, -d / p);
        }
        if (q) {
            db += b * d / q - b;
            px = fmax(px, -db / b);
            pz = fmax(pz, d / q);
        }
    }

    __device__ bool apply(double sx, double sz) {
        if (p) {
            a += sx * da;
            p += sz * d;
            if (!(a > 0. && p > 0.) || !isfinite(a + p)) return false;
        }
        if (q) {
            b += sx * db;
            q -= sz * d;
            if (!(b > 0. && q > 0.) || !isfinite(b + q)) return false;
        }
        return true;
    }
};

struct Slopes {
    Segment cost, bound;

    __device__ bool extra() const { return bound.q > 0.; }

    __device__ double objective(double w) const { return cost.value(w) - bound.q; }

    __device__ double diagonal() const { return cost.inverse() + (extra() ? bound.inverse() : 0.); }

    __device__ double gap(double sx = 0., double sz = 0.) const {
        return cost.gap(sx, sz) + bound.gap(sx, sz);
    }

    __device__ double image(double w, double v) const {
        double z = objective(w) + cost.inverse() * (cost.corr + v);
        if (extra()) z += bound.inverse() * (bound.corr + v);
        return z;
    }
};

struct Stats {
    double rx, rz, mu, pred;
    int terms;

    __device__ double sx() const { return 1. / fmax(1., rx); }

    __device__ double sz() const { return 1. / fmax(1., rz); }

    __device__ double center() const {
        double t = fmin(1., fmax(0., pred / mu));
        return mu * t * t * t / terms;
    }
};

struct Fit {
    int k, m, nnz;
    Slopes *z;
    Stats *s;
    double *x, *dx, *tmp, *rhs, *H, *scale, *diag;

    __device__ double dot(Matrix g, int i, const double *v) const {
        const auto &t = g.sets[i];
        double r = 0.;
        for (int p = t.begin; p < t.end; ++p)
            r += v[g.col[p]];
        return r;
    }
};

__global__ void initialize(Matrix g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    auto t = g.sets[i];
    constexpr double tau = 5.;
    Slopes z{};
    if (t.lo <= 0.) z.cost.p = t.w, z.cost.a = tau;
    if (t.hi > 0.) z.cost.q = t.w, z.cost.b = tau;
    if (t.lo < 0.) z.bound.q = .05 / (tau - t.lo), z.bound.b = tau - t.lo;
    f.z[i] = z;
    atomicAdd(&f.s->terms, int(t.lo <= 0.) + int(t.hi > 0.) + int(t.lo < 0.));
}

__global__ void measure(Matrix g, Fit f, bool affine) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    if (affine)
        atomicAdd(&f.s->pred, f.z[i].gap(f.s->sx(), f.s->sz()));
    else
        atomicAdd(&f.s->mu, f.z[i].gap());
}

__global__ void slopes(Matrix g, Fit f, bool second) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    const auto &t = g.sets[i];
    double r = f.dot(g, i, f.x), center = second ? f.s->center() : 0.;
    Slopes z = f.z[i];
    z.cost.direction(r - fmax(0., t.lo), center, second);
    if (z.extra()) z.bound.direction(r - t.lo, center, second);
    f.z[i] = z;
    f.rhs[i] = -z.image(t.w, 0.);
    if (!second) f.diag[i] = z.diagonal();
}

__global__ void gram(Matrix g, Fit f) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int p = tid / 8;
    if (p >= f.nnz) return;
    int i = g.row[p], r = g.col[p];
    double w = f.diag[i];
    // Each support is sorted. Only the lower triangle is factored.
    for (int k = g.sets[i].begin + tid % 8; k <= p; k += 8)
        atomicAdd(&f.H[r + g.col[k] * f.k], w);
}

__global__ void normalize(Matrix g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.k) return;
    double d = f.H[i * (f.k + 1)];
    if (!(d > 0.) || !isfinite(d)) g.fail(12);
    f.scale[i] = 1. / sqrt(d);
}

__global__ void equilibrate(Fit f) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= f.k * f.k) return;
    int i = t % f.k, j = t / f.k;
    if (i >= j) f.H[t] = i == j ? 1. + 1.e-14 : (f.H[t] * f.scale[i]) * f.scale[j];
}

__global__ void scatter(Matrix g, Fit f, double *out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < f.nnz) atomicAdd(out + g.col[p], f.rhs[g.row[p]]);
}

__global__ void rescale(Fit f, double *v) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < f.k) v[j] *= f.scale[j];
}

__global__ void error_rhs(Matrix g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < f.m) f.rhs[i] = -f.z[i].image(g.sets[i].w, f.dot(g, i, f.dx));
}

__global__ void correct(Fit f) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < f.k) f.dx[j] += f.tmp[j];
}

__global__ void back(Matrix g, Fit f, const int *info) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= f.m) return;
    if (!i && (info[0] || info[1])) g.fail(13);
    double change = f.dot(g, i, f.dx), rx = 0., rz = 0.;
    Slopes z = f.z[i];
    z.cost.back(change, rx, rz);
    if (z.extra()) z.bound.back(change, rx, rz);
    f.z[i] = z;
    atomicMax((unsigned long long *)&f.s->rx, __double_as_longlong(rx));
    atomicMax((unsigned long long *)&f.s->rz, __double_as_longlong(rz));
}

__global__ void update(Matrix g, Fit f) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double sx = .997 * f.s->sx(), sz = .997 * f.s->sz();
    if (i < f.k) f.x[i] += sx * f.dx[i];
    if (i < f.m) {
        Slopes z = f.z[i];
        if (!z.cost.apply(sx, sz) || !z.bound.apply(sx, sz)) g.fail(14);
        f.z[i] = z;
    }
}

// Allocate the aggregate subgradient proportionally to each cost.
// At a group endpoint the excess slope goes only to a column attaining
// that bound. Reverse the selected definitions to obtain row prices.
__global__ void lift(Matrix g, Fit f, double *x, double *z, double *balance) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    int r = g.group[j];
    auto t = g.sets[r];
    Slopes dual = f.z[r];
    double v = f.dot(g, r, f.x);
    x[j] = fmax(0., v);
    x[j + g.n] = fmax(0., -v);
    double y = dual.cost.value(t.w);
    double price = t.lo > 0. ? t.w : (t.hi <= 0. ? -t.w : y);
    double add = (y - price) - dual.bound.q;
    double d = g.c[j] * (price / t.w);
    if (j == (add > 0. ? t.upper : t.lower)) d += add;
    z[j] = g.c[j] - d;
    z[j + g.n] = g.c[j] + d;
    balance[j] = -d;
}

__global__ void upwards(Matrix g, int d, double *y, double *balance) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n || g.level[j] != d) return;
    int i = g.def[j];
    double w = balance[j];
    y[i] = w;
    for (int p = g.p[i]; p < g.p[i + 1]; ++p) {
        int h = g.j[p];
        if (h < g.n && h != j) atomicAdd(balance + h, w);
    }
}

inline bool certify(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &summary,
                    double limit) {
    if (!plausible(raw) || !(tol > 0.) || !(limit > 0.)) return false;
    auto start = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    Basis b;
    Matrix g{};
    Report rep;
    if (!b.reduce(raw, g, rep) || elapsed() >= limit) return false;
    int k = rep.k, m = rep.groups, nb = blocks(m);
    Buffer<Slopes> dual(m);
    Buffer<Stats> state(1);
    state.fill(1);
    Buffer<double> atom(k), dir(k), tmp(k), rhs(m), H(k * k), scale(k), diag(m);
    Buffer<int> info(2);
    info.fill(2);
    atom.fill(k);
    Fit f{k, m, rep.entries, dual.p, state.p, atom.p, dir.p, tmp.p, rhs.p, H.p, scale.p, diag.p};
    initialize<<<nb, nt>>>(g, f);
    ihpr_device::Handles handles;
    handles.init();
    int bytes = 0;
    constexpr auto lower = CUBLAS_FILL_MODE_LOWER;
    checked(cusolverDnDpotrf_bufferSize(handles.dn, lower, k, H.p, k, &bytes));
    Buffer<double> work(std::max(1, bytes));
    auto solve = [&](Buffer<double> &v) {
        v.fill(k);
        scatter<<<blocks(f.nnz), nt>>>(g, f, v.p);
        rescale<<<blocks(k), nt>>>(f, v.p);
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(handles.dn, lower, k, 1, H.p, k, v.p, k, info.p + 1); }));
        rescale<<<blocks(k), nt>>>(f, v.p);
    };
    int count = 0;
    for (;; ++count) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        checked(cudaMemset(state.p, 0, 4 * sizeof(double)));
        measure<<<nb, nt>>>(g, f, false);
        Stats q = state.get();
        double mu = q.mu / q.terms;
        int code = b.state.get().bad;
        if (code || !(mu > 0.) || !std::isfinite(mu) || count > 60 || elapsed() >= limit) {
            return false;
        }
        if (mu < 1.e-10) break;
        for (int pass = 0; pass < 2; pass++) {
            slopes<<<nb, nt>>>(g, f, pass != 0);
            if (!pass) {
                H.fill(k * k);
                gram<<<blocks(8 * f.nnz), nt>>>(g, f);
                normalize<<<blocks(k), nt>>>(g, f);
                equilibrate<<<blocks(k * k), nt>>>(f);
                checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(handles.dn, lower, k, H.p, k, work.p, bytes, info.p); }));
            }
            solve(dir);
            error_rhs<<<nb, nt>>>(g, f);
            solve(tmp);
            correct<<<blocks(k), nt>>>(f);
            checked(cudaMemset(state.p, 0, 2 * sizeof(double)));
            back<<<nb, nt>>>(g, f, info.p);
            if (!pass) measure<<<nb, nt>>>(g, f, true);
        }
        update<<<blocks(std::max(m, k)), nt>>>(g, f);
    }
    Buffer<double> x(raw.n), z(raw.n), y(raw.m), balance(g.n);
    y.fill(raw.m);
    lift<<<blocks(g.n), nt>>>(g, f, x.p, z.p, balance.p);
    for (int d = rep.depth; d > 0; --d)
        upwards<<<blocks(g.n), nt>>>(g, d, y.p, balance.p);
    checked(cudaGetLastError());
    const auto validation = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    summary = validation.summary;
    const bool valid = validation.summary.lifted.passes(tol);
    if (!valid) return false;
    ihpr_cert::publish(r, summary, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}
} // namespace ihpr_marginal
