#pragma once
#include "model.cuh"

namespace ihpr_grid {
__global__ void transverse(Grid g, double *v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nx * g.nx) return;
    int x = i % g.nx, y = i / g.nx;
    v[i] = x == y ? 2 - (x == 0          ? g.meta->left
                         : x == g.nx - 1 ? g.meta->right
                                         : 0.)
                  : (abs(x - y) == 1 ? -1. : 0.);
}

// Precompute reciprocal LDL pivots for every transverse eigenmode.
__global__ void pivots(Grid g, const double *eig, double *inv) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= g.nx) return;
    double last = 0;
    for (int j = 0; j < g.ny; ++j) {
        double pivot = 2 + eig[a] - last - (j == 0 ? g.meta->top : j == g.ny - 1 ? g.meta->bottom : 0.);
        if (!(pivot > 1e-10 && isfinite(pivot))) {
            g.fail(24);
            return;
        }
        inv[j * g.nx + a] = last = 1. / pivot;
    }
}

// Column zero contains the forcing, or the adjoint right side. Other
// columns are the point loads induced by unit boundary controls.
__global__ void sweep(Grid g, int nrhs, const double *v, const double *inv, double *tmp) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int k = id / g.nx, a = id % g.nx;
    if (k >= nrhs) return;
    int cell = k ? g.v[g.control[k - 1]].adjacent : 0;
    int pos = cell / g.nx;
    double weight = k ? v[cell % g.nx + g.nx * a] : 0;
    double *t = tmp + k * g.N + a;
    double last = 0;
    for (int j = 0; j < g.ny; ++j) {
        double rhs = k ? (j == pos ? weight : 0.) : *t;
        last = (rhs + last) * inv[j * g.nx + a];
        *t = last;
        t += g.nx;
    }
    last = 0;
    for (int j = g.ny - 1; j >= 0; --j) {
        t -= g.nx;
        last = fma(inv[j * g.nx + a], last, *t);
        *t = last;
    }
}

struct Green {
    Buffer<double> eig, v, inv;

    bool factor(Grid g, Handles &h) {
        ihpr_time::Span span(ihpr_time::Factor,1,true);
        int n = g.nx;
        v.allocate(n * n);
        eig.allocate(n);
        inv.allocate(g.N);
        transverse<<<blocks(n * n), nt>>>(g, v.p);
        int lwork = 0;
        checked(cusolverDnDsyevd_bufferSize(h.dn, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, v.p,
                                            n, eig.p, &lwork));
        Buffer<double> work(std::max(1, lwork));
        Buffer<int> info(1);
        checked(cusolverDnDsyevd(h.dn, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n, v.p, n, eig.p,
                                 work.p, lwork, info.p));
        if (info.get() != 0) return false;
        pivots<<<blocks(n), nt>>>(g, eig.p, inv.p);
        Info status{};
        checked(cudaMemcpy(&status, g.meta, sizeof(status), cudaMemcpyDeviceToHost));
        return !status.failed;
    }

    void solve(Grid g, Handles &h, const double *rhs, int nrhs, double *out) {
        ihpr_time::Span span(ihpr_time::Linear,1,true,nrhs);
        Buffer<double> tmp(size_t(g.N) * nrhs);
        const double one = 1, zero = 0;
        checked(cublasDgemm(h.bl, CUBLAS_OP_T, CUBLAS_OP_N, g.nx, g.ny, g.nx, &one, v.p, g.nx, rhs, g.nx,
                            &zero, tmp.p, g.nx));
        sweep<<<blocks(nrhs * g.nx), nt>>>(g, nrhs, v.p, inv.p, tmp.p);
        checked(cublasDgemm(h.bl, CUBLAS_OP_N, CUBLAS_OP_N, g.nx, g.ny * nrhs, g.nx, &one, v.p, g.nx, tmp.p,
                            g.nx, &zero, out, g.nx));
    }
};

// Evaluate the coefficient of control k, with k=0 denoting the affine term.
__device__ inline double coefficient(Grid g, const double *field, int j, int k) {
    const Column &v = g.v[j];
    if (v.center >= 0) return field[v.center - g.base + k * g.N];
    if (v.control >= 0) return double(k == v.control + 1);
    if (v.link >= 0) return v.alpha * field[v.adjacent + k * g.N] + (k == 0 ? v.beta : 0.);
    return 0.;
}

__global__ void assemble(Grid g, const double *field, double *G, double *rhs) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= g.nc * (g.k + 1)) return;
    int i = id % g.nc, j = id / g.nc;
    const Cut &r = g.cut[i];
    double value = j == g.k ? r.time_coeff : r.coeff * coefficient(g, field, r.col, j + 1);
    G[id] = value;
    if (!j) rhs[i] = r.rhs - r.coeff * coefficient(g, field, r.col, 0);
    if (!isfinite(value)) g.fail(25);
}

__global__ void recover_field(Grid g, const double *z, const double *state, double *x) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    const Column &v = g.v[j];
    x[j] = g.cost[j] != 0   ? z[g.multi ? g.k + 1 + j : g.k] * g.meta->scale
           : v.control >= 0 ? z[v.control]
                            : coefficient(g, state, j, 0);
}

__global__ void recover_prices(Grid g, const double *p, double *y, double *box, double *local) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.nc) return;
    const Cut &r = g.cut[i];
    double normalized = p[i] * (g.cost[g.t] * g.meta->scale);
    if (r.row < 0)
        atomicAdd(&box[r.col], normalized * r.undo);
    else
        atomicAdd(&y[r.row], normalized * r.undo);
    atomicAdd(&local[r.col], normalized * r.coeff);
}

__global__ void adjoint_rhs(Grid g, const double *local, double *rhs) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    const Column &v = g.v[j];
    if (v.center >= 0)
        atomicAdd(&rhs[v.center - g.base], -local[j]);
    else if (v.link >= 0)
        atomicAdd(&rhs[v.adjacent], -v.alpha * local[j]);
}

__global__ void recover_adjoint(Grid g, const double *adj, const double *local, double *y) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    const Column &v = g.v[j];
    if (v.center >= 0)
        y[v.center] = adj[v.center - g.base];
    else if (v.link >= 0)
        y[v.link] = (adj[v.adjacent] - local[j]) / v.link_coeff;
}
} // namespace ihpr_grid
