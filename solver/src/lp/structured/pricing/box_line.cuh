#pragma once
#include "../common/point.cuh"
#include "../../presolve/row_sparsify_device.h"

// Minimize the cost over a box before considering the rows. On the
// minimizing face, search a one-dimensional segment of the free box.
// If it meets every row, y=0 and z=c certify the global optimum.
namespace ihpr_line {
using ihpr_device::Buffer;
using ihpr_device::blocks;
using ihpr_device::nt;
using ihpr_device::checked;
using Bits = unsigned long long;

struct Limits {
    Bits low, high;
    int bad;

    __device__ void cut(double a, double rhs) {
        // Enforce a*t >= rhs on [0,1]. IEEE encodings of positive
        // doubles preserve order. Exclude NaNs and signed zeros.
        if (!isfinite(a) || isnan(rhs) || rhs > fmax(0., a)) {
            atomicExch(&bad, 1);
        } else if (a > 0. && rhs > 0.) {
            atomicMax(&low, Bits(__double_as_longlong(rhs / a)));
        } else if (a < 0. && rhs > a) {
            atomicMin(&high, Bits(__double_as_longlong(rhs == 0. ? 0. : rhs / a)));
        }
    }
};

struct Model {
    int n, m;
    const int *p, *j;
    const double *a, *c, *l, *u, *b, *h;
    unsigned *degree;
    double *x, *delta, *z;
    Limits *range;
};

__global__ void mark(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    int k = g.p[i], end = g.p[i + 1];
    if (end - k == 1 && g.b[i] == 0. && g.h[i] == 0. && g.a[k] != 0.)
        atomicOr(g.degree + g.j[k], 0x80000000u);
    for (; k < end; ++k)
        atomicAdd(g.degree + g.j[k], 1u);
}

__global__ void face(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    double c = g.c[j], l = g.l[j], u = g.u[j];
    if (!isfinite(l) || !isfinite(u) || !isfinite(u - l) || l > u || !isfinite(c)) {
        atomicExch(&g.range->bad, 1);
        return;
    }
    unsigned d = g.degree[j];
    g.x[j] = c < 0. ? u : l;
    g.z[j] = c;
    if (c == 0. && d >= 0x80000000u && l <= 0. && u >= 0.) g.x[j] = 0.;
    g.delta[j] = (c == 0. && d > 1 && d < 0x80000000u) ? u - l : 0.;
}

__global__ void intersect(Model g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.m) return;
    double r = 0., a = 0.;
    for (int k = g.p[i]; k < g.p[i + 1]; ++k) {
        int j = g.j[k];
        r += g.x[j] * g.a[k];
        a += g.delta[j] * g.a[k];
    }
    g.range->cut(a, g.b[i] - r);
    g.range->cut(-a, r - g.h[i]);
}

__global__ void lift(Model g) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    double t = .5 * (__longlong_as_double(g.range->low) + __longlong_as_double(g.range->high));
    g.x[j] += t * g.delta[j];
}

inline bool certify(const LP_info_gpu &raw, double tol, HPRLP_results &r, HPRLP_solution_summary &summary) {
    int n = raw.n, m = raw.m;
    size_t available = 0, total = 0;
    checked(cudaMemGetInfo(&available, &total));
    if (64ULL * n + 40ULL * m + (size_t(1) << 29) > available) return false;
    Buffer<Limits> state(1);
    Limits a{0, 0x3ff0000000000000ULL, 0};
    checked(cudaMemcpy(state.p, &a, sizeof a, cudaMemcpyHostToDevice));
    Buffer<unsigned> degree(n);
    degree.fill(n);
    Buffer<double> x(n), y(m), z(n), delta(n);
    y.fill(m);
    Model g{n,      m,        raw.A->rowPtr, raw.A->colIndex, raw.A->value, raw.c,  raw.l, raw.u, raw.AL,
            raw.AU, degree.p, x.p,           delta.p,         z.p,          state.p};
    mark<<<blocks(m), nt>>>(g);
    face<<<blocks(n), nt>>>(g);
    if (state.get().bad) return false;
    intersect<<<blocks(m), nt>>>(g);
    a = state.get();
    if (a.bad || a.low > a.high) return false;
    lift<<<blocks(n), nt>>>(g);
    const auto validation = hprlp::row_sparsify::validate_device(&raw, x.p, y.p, z.p);
    summary = validation.summary;
    const bool valid = validation.summary.lifted.passes(tol);
    if (!valid) return false;
    ihpr_cert::publish(r, summary, x.p, y.p, z.p, n, m);
    return true;
}
} // namespace ihpr_line
