#pragma once
#include "price.cuh"
#include "../newton/sparse_newton.cuh"

namespace ihpr_cover {
constexpr int choices = 5;

struct Norms {
    double mu, pr, primal, dual, scale, center, limit;
    int bad;
};

struct Step {
    double t, u, merit;
};

struct Exchange {
    int n, add, bad;
    double bound, best;
};

struct Vector {
    double *x, *z, *y;
};

struct Reduced {
    Input a;
    Entropy e;
    Vector pt, affine, correct;
    int n, *which;
    double *weight, *P, *ref, *h, *rd, *prod, *rhs, *sol, *dual, *trial;
    Norms *stats;
    Step *step;
    Exchange *ex;

    __device__ double scale() const { return e.info->seed / a.m; }

    __device__ double cost(int j) const { return j < n ? a.cost[which[j]] / scale() : 0.; }

    __device__ double at(int j, const double *p) const {
        return j < n ? bundle(a, which[j], p) : -p[j - n];
    }

    __device__ void ax(int j, double *out, double v) const {
        if (j < n) {
            int r = which[j];
            for (int k = a.ptr[r]; k < a.ptr[r + 1]; k++)
                atomicAdd(out + a.rows[k], v);
        } else
            atomicAdd(out + j - n, -v);
    }

    __device__ double correction(int j) const { return stats->center - affine.x[j] * affine.z[j]; }

    __device__ void maxval(double *p, double v) const {
        if (!isfinite(v) || v < 0.)
            atomicMax(&stats->bad, 1);
        else
            atomicMax((unsigned long long *)p, (unsigned long long)__double_as_longlong(v));
    }
};

__global__ void collect(Reduced r, int cap) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.a.n) return;
    if (!r.e.eligible[j]) {
        r.e.x[j] = 0.;
        return;
    }
    int k = atomicAdd(&r.ex->n, 1);
    if (k < cap) r.which[k] = j;
}

__global__ void prepare_rows(Reduced r, bool initial, double eta) {
    int i = blockIdx.x;
    double cov = 0.;
    if (initial)
        for (int k = r.a.row[i] + threadIdx.x; k < r.a.row[i + 1]; k += nt)
            cov += r.e.x[r.a.index[k]];
    if (initial) cov = sum_row(cov);
    if (threadIdx.x) return;
    auto t = r.pt;
    int j = r.n + i;
    double p0 = r.e.p0[i] / r.scale();
    double ref = initial ? r.e.p[i] / r.scale() : t.y[i];
    r.P[i] = eta / p0;
    r.ref[i] = ref;
    t.y[i] = t.z[j] = initial ? fmax(.93 * ref, .08 * p0) : fmax(.999 * ref, .01 * p0);
    t.x[j] = initial ? fmax(.04, cov - 1.) : fmax(.01, r.e.prev[i]);
}

__global__ void prepare_columns(Reduced r, bool initial) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.n) return;
    r.pt.x[j] = fmax(initial ? .04 : .01, r.e.x[r.which[j]]);
    double c = r.cost(j);
    r.pt.z[j] = fmax(c - r.at(j, r.pt.y), (initial ? .003 : .01) * c);
}

__global__ void initialize_work(Reduced r) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= r.a.m) return;
    r.h[i] = 1. - r.P[i] * (r.pt.y[i] - r.ref[i]);
}

__global__ void measure(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.n + r.a.m) return;
    double x = r.pt.x[j], z = r.pt.z[j], c = r.cost(j);
    if (!(x > 0.) || !(z > 0.) || !isfinite(x + z)) {
        atomicMax(&r.stats->bad, 2);
        return;
    }
    double rd = r.at(j, r.pt.y) - c;
    r.rd[j] = rd;
    r.weight[j] = 1. / (z / x + 3.e-6);
    r.ax(j, r.h, -x);
    r.maxval(&r.stats->dual, fabs(rd + z));
    r.maxval(&r.stats->scale, c);
    atomicAdd(&r.stats->pr, c * x);
    atomicAdd(&r.stats->mu, x * z);
}

__global__ void lower_matrix(Reduced r, double *K) {
    int j = blockIdx.x * blockDim.x / 32 + threadIdx.x / 32;
    if (j >= r.n) return;
    int c = r.which[j], start = r.a.ptr[c], length = r.a.ptr[c + 1] - start;
    double w = r.weight[j];
    for (int q = threadIdx.x & 31; q < length * length; q += 32) {
        int row = q / length, col = q % length;
        if (row >= col) atomicAdd(K + r.a.rows[start + row] + r.a.m * r.a.rows[start + col], w);
    }
}

__global__ void finalize_matrix(Reduced r, double *K) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= r.a.m) return;
    r.maxval(&r.stats->primal, fabs(r.h[i]));
    K[i * (r.a.m + 1)] += r.P[i] + r.weight[r.n + i] + 3.e-6;
}

template <bool Corrector> __global__ void residual(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.n + r.a.m) return;
    double u = r.rd[j] + (Corrector ? r.correction(j) / r.pt.x[j] : 0.);
    r.prod[j] = u;
    r.ax(j, r.rhs, -r.weight[j] * u);
}

template <bool Corrector> __global__ void recover(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.n + r.a.m) return;
    auto v = Corrector ? r.correct : r.affine;
    double dx = r.weight[j] * (r.prod[j] + r.at(j, v.y));
    double dz = ((Corrector ? r.correction(j) : 0.) - r.pt.z[j] * dx) / r.pt.x[j] - r.pt.z[j];
    if (!isfinite(dx + dz)) atomicMax(&r.stats->bad, 3);
    v.x[j] = dx;
    v.z[j] = dz;
}

__device__ inline double blend(int k) {
    return k == 0 ? 1. : k == 1 ? .7 : k == 2 ? .35 : k == 3 ? .12 : 0.;
}

template <bool Predictor> __global__ void assess(Reduced r) {
    int k = blockIdx.x, t = threadIdx.x;
    double w = Predictor ? 0. : blend(k);
    double bx = 0., bz = 0., a = 0., b = 0., c = 0.;
    for (int j = t; j < r.n + r.a.m; j += nt) {
        double x = r.pt.x[j], z = r.pt.z[j];
        double dx = Predictor ? r.affine.x[j] : w * r.correct.x[j] + (1. - w) * r.affine.x[j];
        double dz = Predictor ? r.affine.z[j] : w * r.correct.z[j] + (1. - w) * r.affine.z[j];
        bx = fmax(bx, -dx / x);
        bz = fmax(bz, -dz / z);
        a += dx * z;
        b += x * dz;
        c += dx * dz;
    }
    __shared__ double buf[5][nt];
    buf[0][t] = bx;
    buf[1][t] = bz;
    buf[2][t] = a;
    buf[3][t] = b;
    buf[4][t] = c;
    __syncthreads();
    for (int d = nt / 2; d; d >>= 1) {
        if (t < d) {
            buf[0][t] = fmax(buf[0][t], buf[0][t + d]);
            buf[1][t] = fmax(buf[1][t], buf[1][t + d]);
            for (int q = 2; q < 5; q++)
                buf[q][t] += buf[q][t + d];
        }
        __syncthreads();
    }
    if (t) return;
    double rate = Predictor ? 1. : .997;
    double tx = fmin(1., rate / fmax(1.e-30, buf[0][0])), tz = fmin(1., rate / fmax(1.e-30, buf[1][0]));
    double rel = 1. + (tx * buf[2][0] + tz * buf[3][0] + tx * tz * buf[4][0]) / r.stats->mu;
    if (!isfinite(rel)) atomicMax(&r.stats->bad, 4);
    if (Predictor) {
        rel = fmin(1., fmax(0., rel));
        r.stats->center = r.stats->mu / (r.n + r.a.m) * rel * rel * rel;
    } else
        r.step[k] = {tx, tz, rel + .8 * (1. - fmin(tx, tz))};
}

__global__ void move(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.n + r.a.m) return;
    int k = 0;
    for (int i = 1; i < choices; i++)
        if (r.step[i].merit < r.step[k].merit) k = i;
    double w = blend(k);
    auto s = r.step[k];
    double dx = w * r.correct.x[j] + (1. - w) * r.affine.x[j],
           dz = w * r.correct.z[j] + (1. - w) * r.affine.z[j];
    r.pt.x[j] += s.t * dx;
    r.pt.z[j] += s.u * dz;
    if (j < r.a.m) r.pt.y[j] += s.u * (w * r.correct.y[j] + (1. - w) * r.affine.y[j]);
    if (r.stats->bad) atomicMax(&r.ex->bad, r.stats->bad);
}

__global__ void scatter(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < r.n) r.e.x[r.which[j]] = r.pt.x[j];
    if (j < r.a.m) r.e.prev[j] = r.pt.x[r.n + j];
}

__global__ void project_prices(Reduced r) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= r.a.m) return;
    double p = r.pt.y[i];
    if (!isfinite(p)) atomicMax(&r.ex->bad, 7);
    r.pt.y[i] = fmax(0., p);
}

__global__ void separate(Reduced r) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j >= r.a.n) return;
    double q = bundle(r.a, j, r.pt.y) * r.scale() / r.a.cost[j];
    if (!isfinite(q)) atomicMax(&r.ex->bad, 6);
    if (!r.e.eligible[j] && q > 1. + 1.e-8) {
        r.e.eligible[j] = 1;
        atomicAdd(&r.ex->add, 1);
    }
    r.e.ratio[j] = q;
}

__global__ void repair(Reduced r) {
    int i = blockIdx.x;
    double f = 1.;
    for (int k = r.a.row[i] + threadIdx.x; k < r.a.row[i + 1]; k += nt)
        f = fmin(f, 1. / fmax(1., r.e.ratio[r.a.index[k]]));
    double t = min_row(f);
    if (!threadIdx.x) {
        double p = r.pt.y[i];
        if (!isfinite(p) || p < 0.) atomicMax(&r.ex->bad, 7);
        double y = r.trial[i] = (1. - 2.e-14) * t * p * r.scale();
        atomicAdd(&r.ex->bound, y);
    }
}

__global__ void select_dual(Reduced r) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < r.a.m && r.ex->bound > r.ex->best) r.dual[i] = r.trial[i];
}

__global__ void reset(Reduced r) {
    if (r.ex->bound > r.ex->best) r.ex->best = r.ex->bound;
    r.ex->n = r.ex->add = 0;
    r.ex->bound = 0.;
}

__global__ void point(Reduced r, double *x, double *y, double *z) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < r.a.n) {
        x[j] = fmin(r.a.hi[j], fmax(0., r.e.x[j]));
        z[j] = fmax(0., r.a.cost[j] - bundle(r.a, j, r.dual));
    }
    if (j < r.a.m) y[j] = r.dual[j];
}

// Materialize the current columns once per pricing pass. A change in
// support invalidates the symbolic factorization, never the original LP.
__global__ void compressed(Reduced r, int *ptr, int *idx, double *values) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j == r.n && !idx) ptr[j] = 0;
    if (j >= r.n) return;
    int id = r.which[j], b = r.a.ptr[id], e = r.a.ptr[id + 1];
    if (!idx) {
        ptr[j] = e - b;
        return;
    }
    for (int k = b; k < e; k++) {
        int t = ptr[j] + k - b;
        idx[t] = r.a.rows[k];
        values[t] = 1.;
    }
}

__global__ void diagonal(Reduced r, double *metric) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < r.n) metric[j] = r.weight[j];
    if (j < r.a.m) {
        r.maxval(&r.stats->primal, fabs(r.h[j]));
        metric[r.n + j] = .00015 * r.scale() / r.e.p0[j] + r.weight[r.n + j] + 3.e-6;
    }
}

struct SparsePhase {
    Buffer<double> metric, answer;
    ihpr_newton::dss::Pattern pattern;
    ihpr_newton::dss::Factor factor;

    bool init(Reduced r) {
        const int m = r.a.m, n = r.n;
        {
            Buffer<int> ptr(n + 1);
            compressed<<<blocks(n + 1), nt>>>(r, ptr.p, nullptr, nullptr);
            size_t bytes = 0;
            checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, ptr.p, ptr.p, n + 1));
            Buffer<unsigned char> scratch(std::max(size_t(1), bytes));
            checked(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, ptr.p, ptr.p, n + 1));
            int size = 0;
            checked(cudaMemcpy(&size, ptr.p + n, sizeof(int), cudaMemcpyDeviceToHost));
            if (size < n || size > 40 * n) return false;
            Buffer<int> idx(size);
            Buffer<double> value(size);
            compressed<<<blocks(n), nt>>>(r, ptr.p, idx.p, value.p);
            sparseMatrix at{};
            at.row = n;
            at.col = m;
            at.numElements = size;
            at.rowPtr = ptr.p;
            at.colIndex = idx.p;
            at.value = value.p;
            if (!pattern.build_transpose(at, m, n)) return false;
        }
        answer.allocate(m);
        metric.allocate(m + n);
        pattern.values.zero_async(pattern.nnz);
        factor.setup(pattern, answer.p, r.rhs, true);
        return factor.analyze();
    }

    void assemble(Reduced r) {
        diagonal<<<blocks(std::max(r.n, r.a.m)), nt>>>(r, metric.p);
        pattern.update(metric.p);
    }

    bool solve(int m, double *out) {
        factor.solve();
        checked(cudaMemcpyAsync(out, answer.p, m * sizeof(double), cudaMemcpyDeviceToDevice));
        return true;
    }
};

#include "track.cuh"

struct Engine {
    bool large = false;
    Buffer<int> cols, info;
    Buffer<Exchange> ex;
    Buffer<Norms> stats;
    Buffer<Step> step;
    Buffer<double> primal, slack, prices, px, pz, py, cx, cz, cy, weight, P, ref, h, rd, prod, rhs, dual,
        trial, K, work;
    Reduced r{};
    cusolverDnHandle_t handle = nullptr;
    int cap = 0, m = 0, kmax = 0, len = 0;

    ~Engine() {
        if (handle) cusolverDnDestroy(handle);
    }

    bool init(Cold &cold) {
        if (cold.h.active > 65000 || cold.a.m > 10300 || cold.h.longest > 40) return false;
        m = cold.a.m;
        cap = std::min(65000, cold.a.n);
        kmax = cap + m;
        cols.allocate(cap);
        info.allocate(1);
        stats.allocate(1);
        step.allocate(choices);
        ex.allocate(1);
        ex.zero_async(1);
        primal.allocate(kmax);
        slack.allocate(kmax);
        prices.allocate(m);
        px.allocate(kmax);
        pz.allocate(kmax);
        py.allocate(m);
        cx.allocate(kmax);
        cz.allocate(kmax);
        cy.allocate(m);
        weight.allocate(kmax);
        P.allocate(m);
        ref.allocate(m);
        h.allocate(m);
        rd.allocate(kmax);
        prod.allocate(kmax);
        rhs.allocate(m);
        dual.allocate(m);
        dual.zero_async(m);
        trial.allocate(m);
        large = m > 5200;
        r = {cold.a,
             cold.x,
             {primal.p, slack.p, prices.p},
             {px.p, pz.p, py.p},
             {cx.p, cz.p, cy.p},
             0,
             cols.p,
             weight.p,
             P.p,
             ref.p,
             h.p,
             rd.p,
             prod.p,
             rhs.p,
             nullptr,
             dual.p,
             trial.p,
             stats.p,
             step.p,
             ex.p};
        if (large) return true;
        K.allocate(size_t(m) * m);
        checked(cusolverDnCreate(&handle));
        checked(cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, m, K.p, m, &len));
        work.allocate(std::max(1, len));
        return true;
    }

    template <bool Corrector> bool solve(SparsePhase &sp) {
        checked(cudaMemcpyAsync(r.rhs, r.h, m * sizeof(double), cudaMemcpyDeviceToDevice));
        residual<Corrector><<<blocks(r.n + m), nt>>>(r);
        auto v = Corrector ? r.correct : r.affine;
        if (large) {
            if (!sp.solve(m, v.y)) return false;
        } else {
            checked(cudaMemcpyAsync(v.y, r.rhs, m * sizeof(double), cudaMemcpyDeviceToDevice));
            checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(handle, CUBLAS_FILL_MODE_LOWER, m, 1, K.p, m, v.y, m, info.p); }));
        }
        recover<Corrector><<<blocks(r.n + m), nt>>>(r);
        assess<!Corrector><<<Corrector ? choices : 1, nt>>>(r);
        return large || info.get() == 0;
    }

    bool phase(int k, double eta, int limit) {
        collect<<<blocks(r.a.n), nt>>>(r, cap);
        auto prev = ex.get();
        if (prev.bad || prev.n <= 0 || prev.n > cap) return false;
        r.n = prev.n;
        SparsePhase sp;
        if (large && !sp.init(r)) return false;
        if (large) {
            warm_rows<<<m, nt>>>(r);
            warm_columns<<<blocks(r.n), nt>>>(r);
        } else {
            prepare_rows<<<m, nt>>>(r, !k, eta);
            prepare_columns<<<blocks(r.n), nt>>>(r, !k);
        }
        int count = blocks(r.n + m);
        double err = 0.;
        for (int i = 0; i < limit; i++) {
            ihpr_time::Span iteration_time(ihpr_time::Interior);
            stats.zero_async(1);
            if (!large) K.zero_async(size_t(m) * m);
            initialize_work<<<blocks(m), nt>>>(r);
            measure<<<count, nt>>>(r);
            if (large)
                sp.assemble(r);
            else {
                lower_matrix<<<(r.n + 7) / 8, nt>>>(r, K.p);
                finalize_matrix<<<blocks(m), nt>>>(r, K.p);
            }
            auto s = stats.get();
            err = std::max({s.primal, s.dual / std::max(1., s.scale), s.mu / std::max(1., s.pr)});
            if (s.bad || !std::isfinite(err) || s.mu <= 0.) return false;
            if (err < (large ? 1.e-10 : 1.e-9)) break;
            if (large) {
                sp.factor.factor(i == 0);
                if (sp.factor.info()) return false;
            } else {
                checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, m, K.p, m, work.p, len, info.p); }));
                if (info.get()) return false;
            }
            if (!solve<false>(sp) || !solve<true>(sp)) return false;
            move<<<count, nt>>>(r);
        }
        scatter<<<blocks(std::max(r.n, m)), nt>>>(r);
        if (eta > 0.) {
            project_prices<<<blocks(m), nt>>>(r);
            separate<<<blocks(r.a.n), nt>>>(r);
            repair<<<m, nt>>>(r);
            select_dual<<<blocks(m), nt>>>(r);
        }
        checked(cudaGetLastError());
        auto result = ex.get();
        reset<<<1, 1>>>(r);
        return !result.bad;
    }

    bool run(double *x, double *y, double *z) {
        constexpr double eta[] = {.5, .15, .045, .012, .004, .002, .0015, .0012, .0008, 0.};
        constexpr int steps[] = {7, 7, 7, 7, 7, 8, 9, 14, 15, 42};
        if (large) {
            if (!track(r, cap) || !phase(0, 1., 38)) return false;
        } else
            for (int k = 0; k < 10; k++)
                if (!phase(k, eta[k], steps[k])) return false;
        point<<<blocks(std::max(m, r.a.n)), nt>>>(r, x, y, z);
        checked(cudaGetLastError());
        return true;
    }
};
} // namespace ihpr_cover
