#pragma once
#include "forest_units.cuh"
#include <vector>

namespace ihpr_newton::vanish {
// For each signed row s*A*x <= 0 with nonnegative surviving terms,
// every nonzero term must vanish. Record one exposing row per child.
// Only change the working copy, leaving matrix entries and scales intact.
constexpr int absent = 0x7f7f7f7f;

struct View {
    int *layer, *parent, *size, *forced;
};

__global__ void expose(sparseMatrix a, Box b, View h, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.m || h.layer[i]) return;
    bool pos = b.h[i] == 0., neg = b.b[i] == 0., has = false;
    if (!pos && !neg) return;
    for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++) {
        int j = a.colIndex[k];
        double v = a.value[k];
        if (!v || h.forced[j] || (b.l[j] == 0. && b.u[j] == 0.)) continue;
        if (!isfinite(v) || b.l[j] > 0. || b.u[j] < 0.) return;
        has = true;
        pos &= (v > 0. ? b.l[j] == 0. : b.u[j] == 0.);
        neg &= (v > 0. ? b.u[j] == 0. : b.l[j] == 0.);
        if (!pos && !neg) return;
    }
    if (!has) return;
    h.layer[i] = pos ? depth : -depth;
    for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++) {
        int j = a.colIndex[k];
        if (a.value[k] && !h.forced[j] && (b.l[j] != 0. || b.u[j] != 0.)) atomicMin(h.parent + j, i);
    }
}

__global__ void lock(int n, int m, View h, double *lo, double *hi, double *lb, double *ub, int depth) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && h.parent[j] < absent && !h.forced[j]) {
        lo[j] = hi[j] = 0.;
        h.forced[j] = 1;
        atomicAdd(h.size + depth - 1, 1);
    }
    if (j < m && abs(h.layer[j]) == depth) lb[j] = ub[j] = 0.;
}

__global__ void start(Box b, View h, double *y, double *z) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < b.n && (h.parent[j] < absent || (b.l[j] == 0. && b.u[j] == 0.))) z[j] = b.c[j];
    if (j < b.m && h.layer[j]) y[j] = 0.;
}

__global__ void recover(sparseMatrix a, Box b, View h, int depth, double *y, double *z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.m || abs(h.layer[i]) != depth) return;
    if (depth) {
        // All children at this depth have compatible signs. Compute
        // deficits before sending any increments at this depth.
        double sign = h.layer[i] > 0 ? 1. : -1., price = 0.;
        for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++) {
            int j = a.colIndex[k];
            double v = a.value[k] * sign;
            if (h.parent[j] != i || !v) continue;
            double d = -z[j] / v;
            if (d > 0.) price = fmax(price, d * (1. + 1.e-13));
        }
        y[i] = -sign * price;
    }
}

__global__ void apply_price(sparseMatrix a, Box b, View h, int depth, const double *y, double *z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b.m || abs(h.layer[i]) != depth) return;
    double change = -y[i];
    if (!change) return;
    for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++) {
        int j = a.colIndex[k];
        if (h.parent[j] < absent || (b.l[j] == 0. && b.u[j] == 0.)) atomicAdd(z + j, a.value[k] * change);
    }
}

struct Chain {
    Buffer<int> parent, layer, size, forced;
    View h{};
    int depth = 0, total = 0;

    void init(const LP_info_gpu &raw, WorkingCopy &model, int cap) {
        auto &d = model.d;
        parent.allocate(d.n);
        layer.allocate(d.m);
        size.allocate(cap);
        layer.zero_async(d.m);
        size.zero_async(cap);
        forced.allocate(d.n);
        forced.zero_async(d.n);
        checked(cudaMemsetAsync(parent.p, 127, d.n * sizeof(int)));
        h = {layer.p, parent.p, size.p, forced.p};
        Box b = model.orig;
        int dim = blocks(std::max(d.m, d.n));
        for (int step = 1; step <= cap; step++) {
            expose<<<blocks(d.m), nt>>>(*raw.A, b, h, step);
            lock<<<dim, nt>>>(d.n, d.m, h, d.l, d.u, d.AL, d.AU, step);
        }
        std::vector<int> count(cap);
        checked(cudaMemcpy(count.data(), size.p, cap * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < cap; ++i)
            if (count[i]) {
                depth = i + 1;
                total += count[i];
            }
    }

    void lift(const LP_info_gpu &raw, Box orig, double *y, double *z) {
        if (!depth) return;
        start<<<blocks(std::max(raw.m, raw.n)), nt>>>(orig, h, y, z);
        apply_price<<<blocks(raw.m), nt>>>(*raw.A, orig, h, 0, y, z);
        for (int k = depth; k > 0; --k) {
            recover<<<blocks(raw.m), nt>>>(*raw.A, orig, h, k, y, z);
            apply_price<<<blocks(raw.m), nt>>>(*raw.A, orig, h, k, y, z);
        }
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_newton::vanish
