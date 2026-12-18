#pragma once
#include "border_numeric.cuh"

namespace ihpr_newton::border {
// For min c'x with Ax=b, x>=0. Reuse one regularized unweighted
// factor to build primal and dual least-squares estimates. Uniform
// displacements preserve differences between large and small entries.
struct Displacement {
    double lo_x, lo_z, sx, sz, product;
    int invalid;
};

__global__ void unweighted(Box b, Work w, double reg) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < b.n + b.m) w.weight[j] = j < b.n ? 1. : reg;
}

__global__ void extrema(Box b, Work w, Displacement *d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double x = 0., z = 0.;
    if (j < b.n) {
        x = w.atdy[j];
        z = b.c[j] - w.aty[j];
        if (!isfinite(x) || !isfinite(z)) atomicExch(&d->invalid, 1);
    }
    if (j < b.m && !isfinite(w.dy[j])) atomicExch(&d->invalid, 1);
    posmax(x < 0. ? -x : 0., &d->lo_x);
    posmax(z < 0. ? -z : 0., &d->lo_z);
}

__global__ void displace(Box b, Work w, Displacement *d, double beta) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double x = 0., z = 0.;
    if (j < b.n) {
        x = w.atdy[j] + fmax(1.e-4, beta * d->lo_x);
        z = (b.c[j] - w.aty[j]) + fmax(1.e-4, beta * d->lo_z);
        w.step.v[j] = x;
        w.step.p[j] = z;
    }
    accumulate(x, &d->sx);
    accumulate(z, &d->sz);
    accumulate(x * z, &d->product);
}

__global__ void seed(Box b, Work w, double dx, double dz) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < b.m) w.y[j] = w.dy[j];
    if (j >= b.n) return;
    w.a.v[j] = w.a.s[j] = w.step.v[j] + dx;
    w.a.p[j] = w.step.p[j] + dz;
}

// Precondition: setup() succeeded and the domain is the positive orthant.
// Always rebuild the barrier metric on the next update, even on rejection.
inline bool least_start(Solver &ip, double beta = 1.5, double reg = 1.e-6) {
    auto b = ip.b;
    auto w = ip.w;
    unweighted<<<blocks(ip.size), nt>>>(b, w, reg);
    checked(cudaGetLastError());
    ip.pat.update(w.weight);
    ip.fac.factor(true);
    if (ip.fac.info()) return false;
    checked(cudaMemcpyAsync(w.rhs, b.b, sizeof(double) * b.m, cudaMemcpyDeviceToDevice));
    ip.fac.solve();
    ip.AT.run(w.dy, w.atdy);
    checked(cudaMemcpyAsync(w.trial, b.c, sizeof(double) * b.n, cudaMemcpyDeviceToDevice));
    ip.A.run(w.trial, w.rhs);
    ip.fac.solve();
    ip.AT.run(w.dy, w.aty);
    Buffer<Displacement> stats(1);
    stats.zero_async(1);
    int n = blocks(std::max(b.n, b.m));
    extrema<<<n, nt>>>(b, w, stats.p);
    displace<<<n, nt>>>(b, w, stats.p, beta);
    checked(cudaGetLastError());
    auto d = stats.get();
    if (d.invalid || !(d.product > 0.) || !(d.sx > 0.) || !(d.sz > 0.) ||
        !std::isfinite(d.sx + d.sz + d.product))
        return false;
    double dx = .5 * d.product / d.sz, dz = .5 * d.product / d.sx;
    if (!std::isfinite(dx + dz)) return false;
    seed<<<n, nt>>>(b, w, dx, dz);
    checked(cudaGetLastError());
    return true;
}
} // namespace ihpr_newton::border
