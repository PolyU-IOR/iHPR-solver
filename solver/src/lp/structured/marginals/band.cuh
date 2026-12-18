#pragma once
#include "../common/point.cuh"
#include "../../presolve/row_sparsify_device.h"
#include <chrono>

// Minimize a sum of weighted infinity norms of signed marginal values.
// Establish a separate lower bound for each epigraph from the original
// intervals and identities. Attempt a feasibility solve at these bounds.
namespace ihpr_band {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::nt;
using ihpr_device::checked;
constexpr int depth = 6;

struct Node {
    int row, group;
    double w;
};

struct Stats {
    int bad = 0, entries = 0;
    double norm = 0.;
};

struct Model {
    int n, m, k;
    const int *p, *j;
    const double *a, *l, *u, *c, *b, *h;
    Node *node;
    int *ptr, *col, *counter;
    double *lo, *hi, *lower, *upper;
    int2 *trace;
    double *x, *y, *z, *balance, *dual;
    Stats *s;

    __device__ void fail(int i) const { atomicCAS(&s->bad, 0, i); }

    __device__ bool equation(int i) const { return h[i] == 0.; }
};

__global__ void recognize(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int k = g.p[i], end = g.p[i + 1];
    if (g.b[i] != 0.) {
        g.fail(1);
        return;
    }
    if (!g.equation(i)) {
        if (end - k != 3 || !(g.h[i] > 1.e18)) {
            g.fail(2);
            return;
        }
        int j = -1, d = -1, e = -1;
        for (; k < end; k++) {
            int u = g.j[k];
            if (u < g.n)
                j = k;
            else if (u < 2 * g.n)
                d = k;
            else
                e = k;
        }
        if (j < 0 || d < 0 || e < 0 || g.j[j] + g.n != g.j[d] || g.a[j] != g.a[d] || !(g.a[j] < 0.) ||
            !isfinite(g.a[j]) || g.a[e] != 1.) {
            g.fail(3);
            return;
        }
        int r = g.j[j];
        if (atomicCAS(&g.node[r].row, -1, i) != -1) {
            g.fail(4);
            return;
        }
        g.node[r].group = g.j[e] - 2 * g.n;
        g.node[r].w = -g.a[j];
        return;
    }
    if (end - k > 24 || end - k < 4 || (end - k) % 2) {
        g.fail(5);
        return;
    }
    int found = 0;
    for (int s = k; s < end; s++) {
        int j = g.j[s];
        if (j >= g.n) continue;
        bool match = false;
        for (int r = k; r < end; r++)
            if (g.j[r] == j + g.n && g.a[s] == -g.a[r]) match = true;
        if (!match || fabs(g.a[s]) != 1.) {
            g.fail(6);
            return;
        }
        ++found;
        atomicAdd(g.counter + j, 1);
    }
    if (2 * found != end - k) g.fail(7);
    atomicAdd(&g.s->entries, found);
}

__global__ void setup(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < g.k && g.c[j + 2 * g.n] != 1.) g.fail(8);
    if (j >= g.n) return;
    int h = j + g.n;
    if (g.node[j].row < 0 || g.c[j] != 0. || g.c[h] != 0. || g.l[j] < 0. || g.l[h] != 0. ||
        g.u[j] < g.l[j] || g.u[h] < 0. || !(g.u[j] < 1.e14 && g.u[h] < 1.e14) ||
        (g.l[j] > 0. && g.u[h] > 0.) || g.counter[j] <= 0) {
        g.fail(9);
        return;
    }
    g.lo[j] = g.l[j] - g.u[h];
    g.hi[j] = g.u[j];
}

__global__ void transpose(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || !g.equation(i)) return;
    for (int r = g.p[i]; r < g.p[i + 1]; r++) {
        int j = g.j[r];
        if (j >= g.n) continue;
        int k = g.ptr[j] + atomicAdd(g.counter + j, 1);
        g.col[k] = (i + 1) * (g.a[r] > 0. ? 1 : -1);
    }
}

__global__ void ranges(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || !g.equation(i)) return;
    double l = 0., u = 0.;
    for (int r = g.p[i]; r < g.p[i + 1]; r++) {
        int j = g.j[r];
        if (j >= g.n) continue;
        if (g.a[r] > 0.) {
            l += g.lo[j];
            u += g.hi[j];
        } else {
            l -= g.hi[j];
            u -= g.lo[j];
        }
    }
    g.lower[i] = l;
    g.upper[i] = u;
}

__global__ void intersect(Model g, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    double a = g.lo[j], b = g.hi[j], l = a, h = b;
    int2 code{0, 0};
    for (int t = g.ptr[j]; t < g.ptr[j + 1]; t++) {
        int k = g.col[t], i = abs(k) - 1;
        double p = b + (k > 0 ? -g.upper[i] : g.lower[i]);
        double q = a + (k > 0 ? -g.lower[i] : g.upper[i]);
        if (p > l) {
            l = p;
            code.x = k;
        }
        if (q < h) {
            h = q;
            code.y = k;
        }
    }
    if (!(l <= h + 1.e-8)) g.fail(10);
    g.lo[j] = fmin(l, h);
    g.hi[j] = h;
    if (d < depth) g.trace[d * g.n + j] = code;
}

__global__ void winner(Model g) {
    int k = blockIdx.x;
    __shared__ double price[nt];
    __shared__ int best[nt];
    int lane = threadIdx.x, w = -1;
    double a = 0.;
    for (int j = lane; j < g.n; j += nt) {
        double z = g.lo[j] * g.node[j].w;
        if (g.node[j].group == k && z > a) {
            a = z;
            w = j;
        }
    }
    best[lane] = w;
    price[lane] = a;
    for (int step = nt / 2; step; step /= 2) {
        __syncthreads();
        if (lane < step && price[lane] < price[lane + step]) {
            price[lane] = price[lane + step];
            best[lane] = best[lane + step];
        }
    }
    if (lane) return;
    w = best[0];
    if (w < 0) {
        g.fail(11);
        return;
    }
    g.x[2 * g.n + k] = price[0];
    g.y[g.node[w].row] = 1.;
    g.balance[w] = g.node[w].w;
}

__global__ void pull(Model g, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    double p = g.balance[j];
    if (p == 0.) return;
    auto t = g.trace[d * g.n + j];
    int k = p > 0. ? t.x : t.y;
    if (k) atomicAdd(g.dual + (abs(k) - 1), k > 0 ? p : -p);
}

__global__ void repay(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    double a = g.dual[i];
    if (a == 0.) return;
    g.y[i] += a;
    for (int s = g.p[i]; s < g.p[i + 1]; s++) {
        int j = g.j[s];
        if (j < g.n) atomicAdd(g.balance + j, -a * g.a[s]);
    }
}

__global__ void band(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    auto v = g.node[j];
    double r = g.x[2 * g.n + v.group] / v.w;
    g.z[j] = g.balance[j];
    g.z[j + g.n] = 2. * v.w * g.y[v.row] - g.balance[j];
    g.lo[j] = fmax(g.l[j] - g.u[j + g.n], -r);
    g.hi[j] = fmin(g.u[j], r);
}

struct Step {
    double *p, *d, *v, *w, *hat, *sx, *sy;
};

__global__ void metric(Model g, Step s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < g.n) {
        s.sx[i] = 1. / sqrt(g.node[i].w) / (g.ptr[i + 1] - g.ptr[i]);
        s.p[i] = s.v[i] = fmax(g.lo[i], fmin(g.hi[i], 0.));
    }
    if (i >= g.m || !g.equation(i)) return;
    s.d[i] = s.w[i] = 0.;
    double r = 0.;
    for (int k = g.p[i]; k < g.p[i + 1]; k++) {
        int j = g.j[k];
        if (j < g.n) r += 1. / sqrt(g.node[j].w);
    }
    s.sy[i] = 1. / r;
}

template <bool last> __global__ void primal(Model g, Step s, double alpha) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    double r = 0.;
    for (int t = g.ptr[j]; t < g.ptr[j + 1]; t++) {
        int k = g.col[t];
        double v = s.d[abs(k) - 1];
        r += k > 0 ? v : -v;
    }
    double p = fmax(g.lo[j], fmin(g.hi[j], s.p[j] + s.sx[j] * r));
    s.hat[j] = 2. * p - s.p[j];
    if (last)
        s.p[j] = s.v[j] = p;
    else
        s.p[j] = s.hat[j] + alpha * (s.v[j] - s.hat[j]);
}

template <bool last> __global__ void dual(Model g, Step s, double alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m || !g.equation(i)) return;
    double a = 0., v = 0.;
    for (int k = g.p[i]; k < g.p[i + 1]; k++) {
        int j = g.j[k];
        if (j >= g.n) continue;
        a += g.a[k] * s.hat[j];
        if (last) v += g.a[k] * s.p[j];
    }
    double proj = s.d[i] - s.sy[i] * a;
    if (last) {
        s.d[i] = s.w[i] = proj;
        atomicAdd(&g.s->norm, v * v);
    } else {
        double r = 2. * proj - s.d[i];
        s.d[i] = r + alpha * (s.w[i] - r);
    }
}

__global__ void split(Model g, Step s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < g.n) {
        g.x[j] = fmax(s.p[j], 0.);
        g.x[g.n + j] = fmax(-s.p[j], 0.);
    }
}

inline bool certify(const LP_info_gpu &raw, int k, double tol, HPRLP_results &r,
                    HPRLP_solution_summary &summary, double limit) {
    int n = (raw.n - k) / 2, m = raw.m;
    if (k < 1 || k > 16 || n < 64 || n > 500000 || 2 * n + k != raw.n || m <= n || m > 2000000 ||
        !(tol > 0.))
        return false;
    auto start = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    Buffer<Stats> state(1);
    state.fill(1);
    Buffer<Node> node(n);
    node.fill(n, -1);
    Buffer<int> ptr(n + 1), counter(n + 1);
    counter.fill(n + 1);
    Buffer<int2> trace(n * depth);
    Buffer<double> lo(n), hi(n), lower(m), upper(m), x(raw.n), y(m), z(raw.n), balance(n), charges(m);
    x.fill(raw.n);
    z.fill(raw.n);
    y.fill(m);
    balance.fill(n);
    Model g{n,         m,     k,         raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.l,
            raw.u,     raw.c, raw.AL,    raw.AU,        node.p,          ptr.p,        nullptr,
            counter.p, lo.p,  hi.p,      lower.p,       upper.p,         trace.p,      x.p,
            y.p,       z.p,   balance.p, charges.p,     state.p};
    int nx = blocks(n), ny = blocks(m);
    recognize<<<ny, nt>>>(g);
    setup<<<nx, nt>>>(g);
    auto q = state.get();
    if (q.bad || q.entries <= 0) return false;
    checked(cudaMemcpy(ptr.p, counter.p, (n + 1) * sizeof(int), cudaMemcpyDeviceToDevice));
    ihpr_device::prefix(ptr.p, n + 1);
    Buffer<int> col(q.entries);
    g.col = col.p;
    counter.fill(n);
    transpose<<<ny, nt>>>(g);
    auto tighten = [&](int d) {
        ranges<<<ny, nt>>>(g);
        intersect<<<nx, nt>>>(g, d);
    };
    for (int i = 0; i < depth; i++)
        tighten(i);
    winner<<<k, nt>>>(g);
    if (state.get().bad) return false;
    for (int i = depth - 1; i >= 0; --i) {
        charges.fill(m);
        pull<<<nx, nt>>>(g, i);
        repay<<<ny, nt>>>(g);
    }
    band<<<nx, nt>>>(g);
    for (int i = 0; i < 18; i++)
        tighten(depth);
    if (state.get().bad) return false;
    Buffer<double> p(n), d(m), v(n), w(m), hat(n), sx(n), sy(m);
    Step s{p.p, d.p, v.p, w.p, hat.p, sx.p, sy.p};
    metric<<<ny, nt>>>(g, s);
    int steps = 0;
    do {
        for (int i = 1; i < 150; ++i) {
            double a = 1. / (i + 1.);
            primal<false><<<nx, nt>>>(g, s, a);
            dual<false><<<ny, nt>>>(g, s, a);
        }
        checked(cudaMemset(&state.p->norm, 0, sizeof(double)));
        primal<true><<<nx, nt>>>(g, s, 0.);
        dual<true><<<ny, nt>>>(g, s, 0.);
        steps += 150;
        q = state.get();
        if (q.bad || !std::isfinite(q.norm) || elapsed() > limit) return false;
    } while (q.norm > 1.e-16 && steps < 3600);
    split<<<nx, nt>>>(g, s);
    const auto validation = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    summary = validation.summary;
    const bool valid = validation.summary.lifted.passes(tol);
    if (!valid) return false;
    ihpr_cert::publish(r, summary, x.p, y.p, z.p, raw.n, raw.m);
    return true;
}
} // namespace ihpr_band
