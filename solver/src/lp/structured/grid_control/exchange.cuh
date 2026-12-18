#pragma once
#include "epigraph.cuh"

namespace ihpr_grid {
// Geometric support and the strongest initial inequalities. Never use input
// file names. The full matrix is retained for every separation and recovery.
__global__ void first_pool(Grid g, int *selected) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nc) return;
    const int j = g.cut[i].col, q = g.v[j].center - g.base;
    const int a = q % g.nx, b = q / g.nx;
    const bool boundary = a == 0 || b == 0 || a + 1 == g.nx || b + 1 == g.ny;
    selected[i] = int(j == g.t || q < 0 || boundary || (a % 16 == 0 && b % 16 == 0));
}

__global__ void exchange_price(Grid g, const double *rhs, const double *value, int *selected,
                               unsigned long long *worst, int *added) {
    __shared__ double residual[nt];
    __shared__ int position[nt];
    const int l = threadIdx.x, i = blockIdx.x * blockDim.x + l;
    double gap = 0;
    if (i < g.nc) {
        const double v = rhs[i] - (value ? value[i] : 0.);
        if (!isfinite(v)) g.fail(26);
        if (!selected[i] && v > 0) gap = v;
    }
    residual[l] = gap;
    position[l] = i;
    __syncthreads();
    for (int k = nt / 2; k > 0; k /= 2) {
        if (l < k && residual[l + k] > residual[l]) {
            residual[l] = residual[l + k];
            position[l] = position[l + k];
        }
        __syncthreads();
    }
    if (l == 0 && residual[0] > 0) {
        atomicMax(worst, static_cast<unsigned long long>(__double_as_longlong(residual[0])));
        if (residual[0] > 2e-10) {
            selected[position[0]] = 1;
            atomicAdd(added, 1);
        }
    }
}

__global__ void exchange_subset(int n, const int *offset, int *list) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && offset[i + 1] > offset[i]) list[offset[i]] = i;
}

__global__ void exchange_gather(int len, int d, int full, const int *list, const double *G, const double *h,
                                double *g, double *b) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= len * d) return;
    const int i = j % len, k = j / len, row = list[i];
    g[j] = G[row + full * k];
    if (!k) b[i] = h[row];
}

__global__ void exchange_expand(int n, const int *list, const double *small, double *p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[list[i]] = small[i];
}

inline bool exchange(Handles &b, Grid g, double *G, double *h, double *z, double *p) {
    const int l = g.nc, d = g.k + 1;
    // Work on the full finite LP if there is no large reduction to exploit.
    if (l < 512 * d || l < nt * 4) return false;
    const int cap = l / 5;
    Buffer<int> offset(l + 1), selected(l + 1), list(cap), added(1);
    Buffer<double> panel(size_t(cap) * d), right(cap), small(cap), values(l);
    Buffer<unsigned long long> worst(1);
    selected.fill(l + 1);
    first_pool<<<blocks(l), nt>>>(g, selected.p);
    auto separate = [&](const double *r) {
        worst.fill(1);
        added.fill(1);
        exchange_price<<<blocks(l), nt>>>(g, h, r, selected.p, worst.p, added.p);
        checked(cudaGetLastError());
        return added.get();
    };
    separate(nullptr);
    double one = 1., zero = 0.;
    const auto start = std::chrono::steady_clock::now();
    for (int round = 0; round < 9; ++round) {
        ihpr_time::Span iteration_time(ihpr_time::Exchange);
        checked(cudaMemcpy(offset.p, selected.p, (l + 1) * sizeof(int), cudaMemcpyDeviceToDevice));
        prefix(offset.p, l + 1);
        int n = 0;
        checked(cudaMemcpy(&n, offset.p + l, sizeof(int), cudaMemcpyDeviceToHost));
        if (n < d || n > cap) return false;
        exchange_subset<<<blocks(l), nt>>>(l, offset.p, list.p);
        exchange_gather<<<blocks(n * d), nt>>>(n, d, l, list.p, G, h, panel.p, right.p);
        checked(cudaGetLastError());
        Grid t = g;
        t.nc = n;
        if (!minimize(b, t, panel.p, right.p, z, small.p, true)) return false;
        checked(cublasDgemv(b.bl, CUBLAS_OP_N, l, d, &one, G, l, z, 1, &zero, values.p, 1));
        const int change = separate(values.p);
        double v = 0.;
        checked(cudaMemcpy(&v, worst.p, sizeof(double), cudaMemcpyDeviceToHost));
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!change) {
            checked(cudaMemset(p, 0, l * sizeof(double)));
            exchange_expand<<<blocks(n), nt>>>(n, list.p, small.p, p);
            checked(cudaGetLastError());
            return true;
        }
        if (elapsed > 1.5) break;
    }
    return false;
}
} // namespace ihpr_grid
