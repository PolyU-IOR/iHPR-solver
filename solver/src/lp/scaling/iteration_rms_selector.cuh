#pragma once

// Select iteration scaling from the model structure after presolve.
#include "../state/model.cuh"
#include "../kernels/cuda_check.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

namespace hprlp { namespace iteration_rms {
struct Report {
    bool selected = false;
    double unit_fraction = 0, mean_log10_spread = 0, seconds = 0;
};

inline bool select(double unit_fraction, double mean_log10_spread) {
    return std::isfinite(unit_fraction) && std::isfinite(mean_log10_spread) &&
        unit_fraction >= 0.75 && unit_fraction <= 1.0 && mean_log10_spread >= 0.5;
}

namespace detail {
using Count = unsigned long long;
constexpr int threads = 256;
struct Totals { Count unit, nonempty, invalid; double log_spread; };
struct Buffer {
    Totals* data = nullptr;
    Buffer() { CUDA_CHECK(cudaMalloc(&data, sizeof(Totals))); }
    ~Buffer() { if (data) cudaFree(data); }
    void release() { CUDA_CHECK(cudaFree(data)); data = nullptr; }
};

template<class Offset>
__global__ void accumulate(int m, std::int64_t nnz, const Offset* rp,
                           const double* value, Totals* result) {
    __shared__ Count units[threads], nonempty[threads], invalid[threads];
    __shared__ double spread[threads];
    Count u = 0, ne = 0, bad = 0;
    double total = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        bad += rp[0] != 0 || rp[m] != nnz;
    for (std::int64_t row = blockIdx.x*blockDim.x+threadIdx.x; row < m;
         row += static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        const std::int64_t begin = rp[row], end = rp[row+1];
        if (begin < 0 || end < begin || end > nnz) { ++bad; continue; }
        double smallest = INFINITY, largest = 0;
        for (std::int64_t j = begin; j < end; ++j) {
            const double v = fabs(value[j]);
            if (!isfinite(v)) { ++bad; continue; }
            u += v == 1.0;
            if (v > 0) { smallest = fmin(smallest, v); largest = fmax(largest, v); }
        }
        if (largest > 0) {
            ++ne;
            // Difference of logarithms avoids overflow in largest/smallest.
            total += log10(largest)-log10(smallest);
        }
    }
    const int t = threadIdx.x;
    units[t]=u; nonempty[t]=ne; invalid[t]=bad; spread[t]=total;
    __syncthreads();
    for (int step=threads/2; step; step/=2) {
        if (t < step) {
            units[t]+=units[t+step]; nonempty[t]+=nonempty[t+step];
            invalid[t]+=invalid[t+step]; spread[t]+=spread[t+step];
        }
        __syncthreads();
    }
    if (t == 0) {
        atomicAdd(&result->unit,units[0]);
        atomicAdd(&result->nonempty,nonempty[0]);
        atomicAdd(&result->invalid,invalid[0]);
        atomicAdd(&result->log_spread,spread[0]);
    }
}
} // namespace detail

inline Report detect(const LP_info_gpu* lp) {
    const auto start=std::chrono::steady_clock::now();
    if (!lp || !lp->A || lp->m < 0 || lp->n < 0 || lp->A->numElements < 0 ||
        lp->A->row != lp->m || lp->A->col != lp->n ||
        !hprlp_sparse_row_offsets(lp->A) || (lp->A->numElements && !lp->A->value))
        throw std::runtime_error("Iteration RMS selector received an invalid GPU model");
    Report report;
    if (!lp->m || !lp->A->numElements) return report;
    detail::Buffer device;
    CUDA_CHECK(cudaMemset(device.data,0,sizeof(detail::Totals)));
    const int blocks=std::min(4096,static_cast<int>((std::int64_t(lp->m)+255)/256));
    if (hprlp_sparse_has_64bit_offsets(lp->A))
        detail::accumulate<<<blocks,detail::threads>>>(lp->m,lp->A->numElements,
            static_cast<const std::int64_t*>(hprlp_sparse_row_offsets(lp->A)),lp->A->value,device.data);
    else
        detail::accumulate<<<blocks,detail::threads>>>(lp->m,lp->A->numElements,
            static_cast<const int*>(hprlp_sparse_row_offsets(lp->A)),lp->A->value,device.data);
    CUDA_CHECK(cudaGetLastError());
    detail::Totals totals{};
    CUDA_CHECK(cudaMemcpy(&totals,device.data,sizeof(totals),cudaMemcpyDeviceToHost));
    device.release();
    if (totals.invalid)
        throw std::runtime_error("Iteration RMS selector encountered invalid CSR or nonfinite values");
    report.unit_fraction=double(totals.unit)/lp->A->numElements;
    report.mean_log10_spread=totals.nonempty ? totals.log_spread/totals.nonempty : 0;
    report.selected=select(report.unit_fraction,report.mean_log10_spread);
    report.seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return report;
}

inline void print_report(const Report& r) {
    std::printf("ITERATION_RMS_SCREEN {\"selected\":%s,\"unit_coefficient_fraction\":%.17g,"
                "\"row_log10_spread_mean\":%.17g,\"seconds\":%.9f}\n",
                r.selected ? "true" : "false",r.unit_fraction,r.mean_log10_spread,r.seconds);
}
}} // namespace hprlp::iteration_rms
