#pragma once

// Frozen bounded_global_pair_load rule. This header reads the current device
// CSR and bounds only; it never modifies solver state or copies a matrix to CPU.
// API precondition: well-formed native CSR (allocated arrays, finite values,
// unique in-range columns per row). This is not a full untrusted-input validator.
// Cheap CSR range/bound checks and validity checks on inspected five-entry
// equalities and two-entry inequalities conservatively reject detected damage.
#include "../state/model.cuh"
#include "../kernels/cuda_check.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace cr_aware {
using Count = unsigned long long;
struct Report {
    bool skip_cr = false;
    const char* reason = "invalid_input";
    Count equality_rows = 0, stencil_rows = 0, unique_centers = 0;
    Count internal_edges = 0, reciprocal_edges = 0, max_external_pair_degree = 0;
    double seconds = 0;
};
inline bool enabled() {
    const char* value = std::getenv("HPRLP_CR_AWARE");
    return value && std::strcmp(value, "1") == 0;
}
inline void print_report(const Report& r) {
    std::printf("CR_AWARE {\"skip_cr\":%s,\"reason\":\"%s\",\"equality_rows\":%llu,"
                "\"stencil_rows\":%llu,\"unique_centers\":%llu,\"internal_edges\":%llu,"
                "\"reciprocal_edges\":%llu,\"max_external_pair_degree\":%llu,\"seconds\":%.9f}\n",
                r.skip_cr ? "true" : "false", r.reason, r.equality_rows, r.stencil_rows,
                r.unique_centers, r.internal_edges, r.reciprocal_edges,
                r.max_external_pair_degree, r.seconds);
}

namespace detail {
constexpr int threads = 256;
enum { EQ, MATCH, UNIQUE, INTERNAL, RECIPROCAL, MAX_PAIR, INVALID, COUNTERS };

// Every block makes at most one global atomic per counter, including for models
// with tens of millions of rows. Shared memory is reused between reductions.
__device__ inline void sum(Count value, Count* output, Count* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int step = threads/2; step; step /= 2) {
        if (threadIdx.x < step) scratch[threadIdx.x] += scratch[threadIdx.x+step];
        __syncthreads();
    }
    if (threadIdx.x == 0 && scratch[0]) atomicAdd(output, scratch[0]);
    __syncthreads();
}
__device__ inline void maximum(Count value, Count* output, Count* scratch) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (int step = threads/2; step; step /= 2) {
        if (threadIdx.x < step && scratch[threadIdx.x+step] > scratch[threadIdx.x])
            scratch[threadIdx.x] = scratch[threadIdx.x+step];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(output, scratch[0]);
    __syncthreads();
}

template<class Offset, class Index> struct View {
    int m, n;
    std::int64_t nnz;
    const Offset* rp;
    const Index* ci;
    const double *value, *al, *au;
    __device__ bool equal(int row) const { return isfinite(al[row]) && al[row] == au[row]; }
    __device__ bool range(int row, std::int64_t& begin, std::int64_t& end) const {
        begin = rp[row]; end = rp[row+1];
        return begin >= 0 && end >= begin && end <= nnz;
    }
    // >=0 is the center, -1 an ordinary non-template row, -2 malformed data
    // in an inspected five-entry equality. Keep damage separate from coverage.
    __device__ int center(int row) const {
        std::int64_t begin, end;
        if (!equal(row) || !range(row, begin, end) || end-begin != 5) return -1;
        int pivot = 0;
        double a[5];
        Index c[5];
        for (int i = 0; i < 5; ++i) {
            a[i] = value[begin+i]; c[i] = ci[begin+i];
            if (!isfinite(a[i]) || c[i] < 0 || c[i] >= n) return -2;
            for (int j = 0; j < i; ++j) if (c[j] == c[i]) return -2;
            if (fabs(a[i]) > fabs(a[pivot])) pivot = i;
        }
        if (a[pivot] == 0) return -1;
        for (int i = 0; i < 5; ++i) if (i != pivot) {
            if (fabs(a[i]) == fabs(a[pivot]) ||
                fabs(a[i]/a[pivot] + .25) > 1e-10 + 1e-7*.25) return -1;
        }
        return static_cast<int>(c[pivot]);
    }
};

template<class V> __global__ void cheap(V v, Count* counts) {
    __shared__ Count scratch[threads];
    Count eq = 0, matched = 0, invalid = 0;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        invalid += v.rp[0] != 0 || v.rp[v.m] != v.nnz;
    for (std::int64_t row = blockIdx.x*blockDim.x+threadIdx.x; row < v.m;
         row += static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        std::int64_t begin, end;
        if (!v.range(row, begin, end) || isnan(v.al[row]) || isnan(v.au[row]) || v.al[row] > v.au[row]) ++invalid;
        eq += v.equal(row);
        const int center = v.center(row);
        matched += center >= 0;
        invalid += center == -2;
    }
    sum(eq, counts+EQ, scratch); sum(matched, counts+MATCH, scratch);
    sum(invalid, counts+INVALID, scratch);
}

template<class V> __global__ void map_core(V v, int* center_row, unsigned* core, Count* counts) {
    __shared__ Count scratch[threads];
    Count unique = 0;
    for (std::int64_t row = blockIdx.x*blockDim.x+threadIdx.x; row < v.m;
         row += static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        const int center = v.center(row);
        if (center < 0) continue;
        unique += atomicCAS(center_row+center, -1, static_cast<int>(row)) == -1;
        const std::int64_t begin = v.rp[row];
        for (int i = 0; i < 5; ++i) atomicExch(core+v.ci[begin+i], 1u);
    }
    sum(unique, counts+UNIQUE, scratch);
}

// Called only after unique centers have been verified, so a center maps to one
// unambiguous row and each reciprocal edge can be checked in five CSR entries.
template<class V> __global__ void edges(V v, const int* center_row, Count* counts) {
    __shared__ Count scratch[threads];
    Count internal = 0, reciprocal = 0;
    for (std::int64_t center = blockIdx.x*blockDim.x+threadIdx.x; center < v.n;
         center += static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        const int row = center_row[center];
        if (row < 0) continue;
        const std::int64_t begin = v.rp[row];
        for (int i = 0; i < 5; ++i) {
            const auto neighbor = v.ci[begin+i];
            const int target = center_row[neighbor];
            if (neighbor == center || target < 0) continue;
            ++internal;
            const std::int64_t other = v.rp[target];
            for (int j = 0; j < 5; ++j) if (v.ci[other+j] == center) { ++reciprocal; break; }
        }
    }
    sum(internal, counts+INTERNAL, scratch); sum(reciprocal, counts+RECIPROCAL, scratch);
}

template<class V> __global__ void pairs(V v, const unsigned* core, unsigned* external, Count* counts) {
    __shared__ Count scratch[threads];
    Count invalid = 0;
    for (std::int64_t row = blockIdx.x*blockDim.x+threadIdx.x; row < v.m;
         row += static_cast<std::int64_t>(blockDim.x)*gridDim.x) {
        std::int64_t begin, end;
        if (v.equal(row) || !v.range(row, begin, end) || end-begin != 2) continue;
        const auto a = v.ci[begin], b = v.ci[begin+1];
        if (a < 0 || b < 0 || a >= v.n || b >= v.n || a == b ||
            !isfinite(v.value[begin]) || !isfinite(v.value[begin+1])) { ++invalid; continue; }
        if (core[a] == core[b]) continue;
        const int column = static_cast<int>(core[a] ? b : a);
        // Collapse a warp's repeated hub-column increments to one atomic.
#if __CUDA_ARCH__ >= 700
        const unsigned group = __match_any_sync(__activemask(), column);
        if ((threadIdx.x & 31) == __ffs(group)-1) atomicAdd(external+column, __popc(group));
#else
        atomicAdd(external+column, 1u);
#endif
    }
    sum(invalid, counts+INVALID, scratch);
}
static __global__ void max_pairs(int n, const unsigned* external, Count* counts) {
    __shared__ Count scratch[threads];
    Count largest = 0;
    for (std::int64_t col = blockIdx.x*blockDim.x+threadIdx.x; col < n;
         col += static_cast<std::int64_t>(blockDim.x)*gridDim.x)
        if (external[col] > largest) largest = external[col];
    maximum(largest, counts+MAX_PAIR, scratch);
}

inline int blocks(int size) { return std::max(1, std::min(4096, static_cast<int>((static_cast<std::int64_t>(size)+threads-1)/threads))); }
template<class T> struct Buffer {
    T* data = nullptr;
    explicit Buffer(size_t n) { CUDA_CHECK(cudaMalloc(&data, n*sizeof(T))); }
    void free() { if (data) { CUDA_CHECK(cudaFree(data)); data = nullptr; } }
    ~Buffer() { if (data) cudaFree(data); } // Exception cleanup only; success frees are checked.
};

template<class Offset, class Index> Report analyze(const LP_info_gpu* lp) {
    const auto* a = lp->A;
    const View<Offset, Index> view{lp->m, lp->n, a->numElements,
        static_cast<const Offset*>(hprlp_sparse_row_offsets(a)),
        static_cast<const Index*>(hprlp_sparse_column_indices(a)), a->value, lp->AL, lp->AU};
    Buffer<Count> counts(COUNTERS);
    CUDA_CHECK(cudaMemset(counts.data, 0, COUNTERS*sizeof(Count)));
    Count host[COUNTERS]{};
    auto copy = [&]() { CUDA_CHECK(cudaMemcpy(host, counts.data, sizeof(host), cudaMemcpyDeviceToHost)); };
    cheap<<<blocks(lp->m), threads>>>(view, counts.data);
    CUDA_CHECK(cudaGetLastError()); copy();
    Report r; r.equality_rows = host[EQ]; r.stencil_rows = host[MATCH];
    if (host[INVALID]) r.reason = "invalid_input";
    else if (!r.stencil_rows) r.reason = "no_stencil_rows";
    else if (10*r.stencil_rows < 9*r.equality_rows) r.reason = "low_equality_coverage";
    else {
        Buffer<int> center_row(lp->n);
        Buffer<unsigned> core(lp->n), external(lp->n);
        CUDA_CHECK(cudaMemset(center_row.data, 0xff, lp->n*sizeof(int)));
        CUDA_CHECK(cudaMemset(core.data, 0, lp->n*sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(external.data, 0, lp->n*sizeof(unsigned)));
        map_core<<<blocks(lp->m), threads>>>(view, center_row.data, core.data, counts.data);
        CUDA_CHECK(cudaGetLastError()); copy();
        r.unique_centers = host[UNIQUE];
        if (r.unique_centers != r.stencil_rows) r.reason = "duplicate_centers";
        else {
            edges<<<blocks(lp->n), threads>>>(view, center_row.data, counts.data);
            CUDA_CHECK(cudaGetLastError());
            pairs<<<blocks(lp->m), threads>>>(view, core.data, external.data, counts.data);
            CUDA_CHECK(cudaGetLastError());
            max_pairs<<<blocks(lp->n), threads>>>(lp->n, external.data, counts.data);
            CUDA_CHECK(cudaGetLastError()); copy();
            r.internal_edges = host[INTERNAL]; r.reciprocal_edges = host[RECIPROCAL];
            r.max_external_pair_degree = host[MAX_PAIR];
            if (host[INVALID]) r.reason = "invalid_input";
            else if (10*r.internal_edges < 36*r.stencil_rows) r.reason = "low_internal_neighbor_fraction";
            else if (100*r.reciprocal_edges < 99*r.internal_edges) r.reason = "low_reciprocal_fraction";
            else if (r.max_external_pair_degree > r.stencil_rows) r.reason = "excess_external_pair_load";
            else { r.skip_cr = true; r.reason = "bounded_global_pair_load"; }
        }
        external.free(); core.free(); center_row.free();
    }
    counts.free();
    return r;
}
} // namespace detail

inline Report detect(const LP_info_gpu* lp) {
    const auto start = std::chrono::steady_clock::now();
    // Includes pending input work, allocation, copies of counters, cleanup, and
    // synchronization in measured wall time. CUDA failures propagate to solver.
    CUDA_CHECK(cudaDeviceSynchronize());
    Report r;
    if (lp && lp->A && lp->m >= 0 && lp->n >= 0 && lp->A->numElements >= 0 &&
        lp->A->row == lp->m && lp->A->col == lp->n &&
        hprlp_sparse_row_offsets(lp->A) && (!lp->m || (lp->AL && lp->AU)) &&
        (!lp->A->numElements || (lp->A->value && hprlp_sparse_column_indices(lp->A)))) {
        if (hprlp_sparse_has_64bit_offsets(lp->A)) {
            if (hprlp_sparse_has_64bit_column_indices(lp->A)) r = detail::analyze<std::int64_t, std::int64_t>(lp);
            else r = detail::analyze<std::int64_t, int>(lp);
        } else {
            if (hprlp_sparse_has_64bit_column_indices(lp->A)) r = detail::analyze<int, std::int64_t>(lp);
            else r = detail::analyze<int, int>(lp);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    r.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return r;
}
} // namespace cr_aware
