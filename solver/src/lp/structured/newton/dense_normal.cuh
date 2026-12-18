#pragma once
#include "../common/device.cuh"
// Small dense normal system for a quotient of a sparse LP.
// The matrix, pivot data and both right hand sides stay on the device.
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cmath>
#include <stdexcept>

namespace ihpr_newton {
using ihpr_device::Buffer;
using ihpr_device::nt;
using ihpr_device::blocks;
using ihpr_device::checked;

__global__ void materialize(sparseMatrix a, double *out) {
    int i = blockIdx.x;
    for (int p = a.rowPtr[i] + threadIdx.x; p < a.rowPtr[i + 1]; p += blockDim.x)
        out[i + a.row * a.colIndex[p]] = a.value[p];
}

__global__ void weighted(int m, int size, const double *a, const double *w, double *out) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < size) out[i] = a[i] * w[i / m];
}

__global__ void add_regularizer(int m, const double *w, double *a) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < m) a[i * m + i] += w[i];
}

struct Pattern {
    Buffer<double> a, scaled, mat;
    const double *weight = nullptr;
    int m = 0, n = 0;

    bool build(const LP_info_gpu &lp) {
        m = lp.m;
        n = lp.n;
        if (m <= 0 || m > 1152 || n <= 0 || 1LL * m * n > 10000000 || !lp.A || !lp.AT) return false;
        a.allocate(m * n);
        scaled.allocate(m * n);
        mat.allocate(m * m);
        a.zero_async(m * n);
        materialize<<<m, nt>>>(*lp.A, a.p);
        checked(cudaGetLastError());
        return true;
    }

    void update(const double *w) {
        weight = w;
        weighted<<<blocks(m * n), nt>>>(m, m * n, a.p, w, scaled.p);
        checked(cudaGetLastError());
    }
};

struct Factor {
    Pattern *p = nullptr;
    Buffer<int> flag;
    Buffer<double> work;
    int len = 0;
    double *x = nullptr, *rhs = nullptr;
    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t chol = nullptr;

    ~Factor() {
        if (chol) cusolverDnDestroy(chol);
        if (blas) cublasDestroy(blas);
    }

    void setup(Pattern &pat, double *solution, double *right, bool) {
        p = &pat;
        x = solution;
        rhs = right;
        checked(cublasCreate(&blas));
        checked(cusolverDnCreate(&chol));
        flag.allocate(1);
        checked(cusolverDnDpotrf_bufferSize(chol, CUBLAS_FILL_MODE_LOWER, p->m, p->mat.p, p->m, &len));
        work.allocate(std::max(1, len));
    }

    bool analyze() { return p != nullptr && p->weight; }

    void factor(bool) {
        int m = p->m, n = p->n;
        const double one = 1., zero = 0.;
        checked(cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, m, m, n, &one, p->scaled.p, m, p->a.p, m, &zero,
                            p->mat.p, m));
        add_regularizer<<<blocks(m), nt>>>(m, p->weight + n, p->mat.p);
        checked(cudaGetLastError());
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(chol, CUBLAS_FILL_MODE_LOWER, m, p->mat.p, m, work.p, len, flag.p); }));
    }

    int info() { return flag.get(); }

    void solve() {
        checked(cudaMemcpyAsync(x, rhs, sizeof(double) * p->m, cudaMemcpyDeviceToDevice));
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(chol, CUBLAS_FILL_MODE_LOWER, p->m, 1, p->mat.p, p->m, x, p->m, flag.p); }));
        if (flag.get()) throw std::runtime_error("dense solve failure");
    }
};
} // namespace ihpr_newton
