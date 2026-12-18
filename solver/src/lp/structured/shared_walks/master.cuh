#pragma once
#include "walks.cuh"
#include "../paths/newton.cuh"

namespace ihpr_star {
namespace walks {
namespace qp = ihpr_path::master;

struct StepInfo {
    double value, bound, primal, overload, projected, ends, prices, excess;
    int n, bad;
};

struct Iterate {
    double *price, *old, *gradient, *slope;
    double *soft, *hard, *entropy, *reach, *push, *prob, *tangent;
    int *idx, *keys;
    StepInfo *info;
};

__global__ void backward(Table t, Iterate x, int start, int count, double T) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= count) return;
    u += start;
    int a = t.offset[u], b = t.offset[u + 1];
    double lo = CUDART_INF, h = CUDART_INF;
    for (int j = a; j < b; j++) {
        auto z = t.arcs[j];
        double w = x.price[z.gate] + z.extra;
        h = fmin(h, w + (z.next >= 0 ? x.hard[z.next] : 0.));
        double v = w + (z.next >= 0 ? x.soft[z.next] : 0.);
        lo = fmin(lo, v);
        x.prob[j] = v;
    }
    double den = 0., s = 0.;
    for (int j = a; j < b; j++) {
        int v = t.arcs[j].next;
        double q = (lo - x.prob[j]) / T;
        double val = q > -735. ? exp(q) : 0.;
        x.prob[j] = val;
        x.tangent[j] = q + (v >= 0 ? x.entropy[v] : 0.);
        s += val * x.tangent[j];
        den += val;
    }
    if (!isfinite(h) || !isfinite(s) || !(den >= 1.) || !isfinite(lo)) atomicExch(&x.info->bad, 1);
    double l = log(den);
    x.hard[u] = h;
    x.soft[u] = lo - T * l;
    x.entropy[u] = s / den - l;
    // d log p_e / d log T includes the derivative of both suffixes.
    for (int j = a; j < b; j++) {
        double p = x.prob[j] / den;
        x.prob[j] = p;
        x.tangent[j] = p * (s / den - x.tangent[j]);
    }
}

__global__ void push_flow(Table t, Iterate x, int start, int count, int nc) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= count) return;
    u += start;
    bool source = !start;
    double f = source ? 1. : x.reach[u], d = source ? 0. : x.push[u];
    if (source) x.reach[u] = 1.;
    if (!f && !d) return;
    for (int j = t.offset[u]; j < t.offset[u + 1]; j++) {
        auto e = t.arcs[j];
        double z = f * x.prob[j], w = d * x.prob[j] + f * x.tangent[j];
        if (e.next >= 0) {
            atomicAdd(x.reach + e.next, z);
            atomicAdd(x.push + e.next, w);
        } else
            atomicAdd(&x.info->ends, z);
        if (e.gate < nc) {
            atomicAdd(x.gradient + e.gate, -z);
            atomicAdd(x.slope + e.gate, w);
        }
        if (e.extra) atomicAdd(&x.info->excess, z * e.extra);
    }
}

__global__ void reset_price_data(Iterate x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i <= n) {
        x.gradient[i] = 1.;
        x.slope[i] = 0.;
        x.idx[i] = none;
    }
}

__global__ void report(Iterate x, int m, int sources, int base, double T) {
    double cost = 0., pg = 0., violation = 0.;
    for (int k = threadIdx.x; k < m; k += blockDim.x) {
        double y = x.price[k], g = x.gradient[k];
        cost += y;
        if (y < 0. || !isfinite(y) || !isfinite(g) || !isfinite(x.slope[k])) atomicExch(&x.info->bad, 2);
        pg = fmax(pg, fabs(fmin(g, y / T)));
        violation = fmax(violation, -g);
        if (y > 0. || g < -1.e-11) {
            int t = atomicAdd(&x.info->n, 1);
            x.keys[t] = k;
            x.idx[k] = t;
        }
    }
    __shared__ double a[nt], b[nt], c[nt];
    int i = threadIdx.x;
    a[i] = cost;
    b[i] = pg;
    c[i] = violation;
    __syncthreads();
    for (int k = nt / 2; k > 0; k >>= 1) {
        if (i < k) {
            a[i] += a[i + k];
            b[i] = fmax(b[i], b[i + k]);
            c[i] = fmax(c[i], c[i + k]);
        }
        __syncthreads();
    }
    if (!i) {
        auto &r = *x.info;
        double h = base - a[0], v = h;
        for (int j = 0; j < sources; j++) {
            v += x.soft[j];
            h += x.hard[j];
        }
        r.value = -v;
        r.bound = h;
        r.primal = base + r.excess;
        r.overload = c[0];
        r.projected = b[0];
        r.prices = a[0];
        if (!isfinite(v) || !isfinite(h) || !isfinite(r.primal) || !isfinite(r.ends) ||
            fabs(r.ends - sources) > 1.e-8)
            r.bad = 3;
    }
}

// D[u,k] is conditional expected remaining usage of gate k. Contributions
// from a visit followed by a later visit give ordered moment entries.
__global__ void moments(Table t, Iterate x, double *D, double *cross, int r, int first, int count) {
    int i = blockIdx.x + first;
    if (i >= count + first) return;
    double f = x.reach[i];
    for (int k = threadIdx.x; k < r; k += blockDim.x) {
        double v = 0.;
        if (f > 1.e-22)
            for (int j = t.offset[i]; j < t.offset[i + 1]; j++) {
                double p = x.prob[j];
                if (p <= 1.e-25) continue;
                auto e = t.arcs[j];
                int z = x.idx[e.gate];
                double next = e.next >= 0 ? D[e.next * r + k] : 0.;
                v += p * (next + double(z == k));
                if (z >= 0 && next > 1.e-25) atomicAdd(cross + z * r + k, f * p * next);
            }
        D[i * r + k] = v;
    }
}

__global__ void finish_cov(Iterate x, const double *D, const double *cross, int r, int sources, double *cov,
                           qp::Vector v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < r) {
        int z = x.keys[i];
        v.g[i] = x.gradient[z];
        v.mu[i] = x.price[z];
        v.slope[i] = x.slope[z];
    }
    if (i >= r * r) return;
    int u = i / r, k = i % r;
    if (k < u) return;
    double w = cross[i] + cross[k * r + u];
    if (u == k) w += 1. - x.gradient[x.keys[u]];
    // The demand walks are independent. Center the second moment per source.
    for (int j = 0; j < sources; j++)
        w -= D[j * r + u] * D[j * r + k];
    cov[i] = w;
}

__global__ void trial(Iterate x, int n, qp::Vector v, double step, double predict) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = x.keys[i];
    x.price[j] = fmax(0., x.old[j] + step * v.dx[i] + predict * v.tangent[i]);
}

__global__ void accumulate(Table t, Iterate x, double *centers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t.n) return;
    for (int j = t.offset[i]; j < t.offset[i + 1]; j++)
        atomicAdd(centers + t.arcs[j].center, x.reach[i] * x.prob[j]);
}

struct Master {
    Buffer<double> vars, states, terms, cross, D;
    Buffer<int> ranks, keep;
    Buffer<StepInfo> result;
    Iterate x{};
    StepInfo z{};
    qp::PriceNewton solver;
    int n = 0, sweeps = 0, capacity = 0, fail = 0;
    int start[depth_limit + 1]{};
    double T = .08;

    bool init(const Network &w) {
        auto a = w.a;
        auto t = w.t;
        int m = a.nc + 1, N = t.n;
        capacity = std::min(a.nc, std::min(qp::max_price, 100000000 / N));
        if (capacity < 1 || w.h.classes > 4096) return false;
        vars.allocate(4 * m);
        vars.fill_all();
        states.allocate(5 * N);
        terms.allocate(2 * t.m);
        cross.allocate(capacity * capacity);
        D.allocate(size_t(capacity) * N);
        ranks.allocate(2 * m);
        keep.allocate(capacity);
        result.allocate(1);
        for (int i = 0; i < w.h.depth; i++)
            start[i + 1] = start[i] + w.h.layer[i];
        double *v = vars.p, *s = states.p;
        x = {v,         v + m,     v + 2 * m, v + 3 * m,     s,       s + N,       s + 2 * N,
             s + 3 * N, s + 4 * N, terms.p,   terms.p + t.m, ranks.p, ranks.p + m, result.p};
        solver.allocate_qp(capacity);
        solver.fun.C.allocate(capacity * capacity);
        solver.fun.a.C = solver.fun.C.p;
        return true;
    }

    bool evaluate(const Network &w) {
        auto a = w.a;
        auto t = w.t;
        if (++sweeps > 250) {
            fail = 1;
            return false;
        }
        result.fill_all();
        checked(cudaMemsetAsync(x.reach, 0, 2 * t.n * sizeof(double)));
        reset_price_data<<<blocks(a.nc + 1), nt>>>(x, a.nc);
        for (int k = w.h.depth - 1; k >= 0; k--) {
            int q = w.h.layer[k];
            if (q) backward<<<blocks(q), nt>>>(t, x, start[k], q, T);
        }
        for (int k = 0; k < w.h.depth; k++) {
            int q = w.h.layer[k];
            if (q) push_flow<<<blocks(q), nt>>>(t, x, start[k], q, a.nc);
        }
        report<<<1, nt>>>(x, a.nc, w.h.classes, w.h.base, T);
        checked(cudaGetLastError());
        z = result.get();
        if (z.bad) fail = 10 + z.bad;
        return !z.bad;
    }

    bool direction(const Network &w) {
        n = z.n;
        if (n <= 0 || n > capacity) {
            fail = 2;
            return false;
        }
        solver.b.r = n;
        solver.fun.a.r = n;
        checked(cudaMemsetAsync(cross.p, 0, n * n * sizeof(double)));
        for (int k = w.h.depth - 1; k >= 0; k--) {
            int q = w.h.layer[k];
            if (q) moments<<<q, nt>>>(w.t, x, D.p, cross.p, n, start[k], q);
        }
        finish_cov<<<blocks(n * n), nt>>>(x, D.p, cross.p, n, w.h.classes, solver.fun.a.C, solver.v);
        checked(cudaGetLastError());
        if (!solver.solve_qp(T)) {
            fail = 3;
            return false;
        }
        checked(cudaMemcpyAsync(x.old, x.price, sizeof(double) * w.a.nc, cudaMemcpyDeviceToDevice));
        // Price trials change the proposed active set. Preserve the indices
        // used by this factorization until a step has been accepted.
        checked(cudaMemcpyAsync(keep.p, x.keys, sizeof(int) * n, cudaMemcpyDeviceToDevice));
        return true;
    }

    void propose(double alpha, double prediction) {
        auto frozen = x;
        frozen.keys = keep.p;
        trial<<<blocks(n), nt>>>(frozen, n, solver.v, alpha * T, prediction);
        checked(cudaGetLastError());
    }

    bool run(const Network &w) {
        T = .08;
        for (int k = 0; k < 18; k++) {
            if (!evaluate(w)) return false;
            for (int j = 0; j <= 14; j++) {
                bool end = T <= 1.01e-6;
                if (end && z.projected <= 3.e-8 && z.overload <= 1.e-8) return true;
                // With no positive or violated gate there is no price system.
                // Re-evaluate the tight limit. Congestion can reappear there.
                if (!z.n && !end) {
                    T = 1.e-6;
                    break;
                }
                if (!direction(w)) return false;
                double dec = solver.q.dec;
                if (!std::isfinite(dec) || dec < -1.e-7) {
                    fail = 4;
                    return false;
                }
                if (!end && (z.projected < 3.e-5 || j == 14)) {
                    double U = std::max(1.e-6, T * .32);
                    propose(1., U - T);
                    T = U;
                    break;
                }
                double alpha = 1., f = z.value;
                for (int l = 0;; l++) {
                    propose(alpha, 0.);
                    if (!evaluate(w)) return false;
                    if (z.value <= f - .015 * alpha * dec * T + 3.e-12) break;
                    if (l >= 32) {
                        fail = 5;
                        return false;
                    }
                    alpha *= .5;
                }
                if (j == 14) {
                    fail = 6;
                    return false;
                }
            }
        }
        fail = 7;
        return false;
    }
};
} // namespace walks
} // namespace ihpr_star
