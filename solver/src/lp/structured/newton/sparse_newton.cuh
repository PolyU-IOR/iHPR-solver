// Reusable sparse normal-equation pattern for diagonal primal metrics.
// Graph ordering is symbolic. Numeric assembly and factorization stay on device.
#pragma once
#include "guarded_raw.cuh"
#include <cudss.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <stdexcept>

namespace ihpr_newton::dss {
using ihpr_device::checked;

inline void checked(cudssStatus_t status) {
    if (status != CUDSS_STATUS_SUCCESS)
        throw std::runtime_error("sparse factorization status " + std::to_string(int(status)));
}

using Key = unsigned long long;

struct Terms {
    int *j;
    double *a;
};

__global__ void count_products(sparseMatrix at, Key *start, int *high) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j == at.row) start[j] = 0;
    if (j >= at.row) return;
    Key k = at.rowPtr[j + 1] - at.rowPtr[j];
    start[j] = k * (k + 1) / 2;
    if (k > 128) atomicMax(high, int(k));
}

__device__ inline Key key(int i, int j) {
    return (Key(i) << 32) | Key(j);
}

__global__ void products(sparseMatrix at, int m, const Key *start, Key *keys, int *order, Terms terms) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j < m) {
        keys[j] = key(j, j);
        order[j] = j;
        terms.a[j] = 1.;
        terms.j[j] = at.row + j;
    }
    if (j >= at.row) return;
    int pos = m + int(start[j]);
    int first = at.rowPtr[j], last = at.rowPtr[j + 1];
    for (int p = first; p < last; p++) {
        int u = at.colIndex[p];
        for (int q = first; q <= p; q++, pos++) {
            int v = at.colIndex[q];
            keys[pos] = key(max(u, v), min(u, v));
            order[pos] = pos;
            double factor = p != q && u == v ? 2. : 1.;
            terms.a[pos] = factor * at.value[p] * at.value[q];
            terms.j[pos] = j;
        }
    }
}

__global__ void boundaries(int n, const Key *keys, int *flag) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) flag[i] = (i == 0 || keys[i - 1] != keys[i]);
}

__global__ void gather(int n, int m, const Key *keys, const int *order, const int *prefix, int *segments,
                       int *ptr, int *col, Terms input, Terms sorted, int *diag) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i == n) {
        ptr[m] = prefix[n - 1];
        segments[prefix[n - 1]] = n;
    }
    if (i >= n) return;
    int from = order[i];
    sorted.j[i] = input.j[from];
    sorted.a[i] = input.a[from];
    if (i && keys[i] == keys[i - 1]) return;
    int row = int(keys[i] >> 32), k = prefix[i] - 1;
    segments[k] = i;
    col[k] = int(unsigned(keys[i]));
    if (row == col[k]) diag[row] = k;
    if (!i || int(keys[i - 1] >> 32) != row) ptr[row] = k;
}

__global__ void find_wide(int size, const int *segments, int *list, int *counter) {
    int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k < size && segments[k + 1] - segments[k] > 64) list[atomicAdd(counter, 1)] = k;
}

template <bool wide>
__global__ void assemble(int size, const int *segments, const int *list, Terms sorted, const double *metric,
                         double *values) {
    int k = wide ? list[blockIdx.x] : int(blockDim.x * blockIdx.x + threadIdx.x);
    if (k >= size) return;
    int start = segments[k], end = segments[k + 1];
    if (!wide && end - start > 64) return;
    double sum = 0.;
    for (int p = start + (wide ? int(threadIdx.x) : 0); p < end; p += wide ? nt : 1)
        sum = fma(sorted.a[p], metric[sorted.j[p]], sum);
    if constexpr (!wide) {
        values[k] = sum;
    } else {
        __shared__ double partial[nt / 32];
        for (int d = 16; d; d /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, d);
        if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = sum;
        __syncthreads();
        if (threadIdx.x < 32) {
            double total = threadIdx.x < nt / 32 ? partial[threadIdx.x] : 0.;
            for (int d = 16; d; d /= 2)
                total += __shfl_down_sync(0xffffffff, total, d);
            if (!threadIdx.x) values[k] = total;
        }
    }
}

struct Pattern {
    Buffer<int> segments, rows, cols, source, wide, diagonal;
    Buffer<double> factors, values;
    int m = 0, n = 0, nnz = 0, expansion = 0, wide_count = 0;

    bool build(const LP_info_gpu &model) {
        if (!model.A || !model.AT || !model.AT->rowPtr || !model.AT->colIndex || !model.AT->value ||
            !model.A->rowPtr || !model.A->colIndex || !model.A->value || model.m <= 0 || model.n <= 0 ||
            model.m > 5000000 || model.n > 6000000 || model.A->numElements > 40000000)
            return false;
        return build_transpose(*model.AT, model.m, model.n);
    }

    bool build_transpose(sparseMatrix at, int height, int width) {
        if (height <= 0 || width <= 0 || height > 5000000 || width > 6000000 || !at.rowPtr ||
            !at.colIndex || !at.value || at.numElements > 40000000)
            return false;
        m = height;
        n = width;
        if (at.row != n || at.col != m) return false;
        Buffer<int> high(1);
        Buffer<Key> offsets(n + 1);
        checked(cudaMemset(high.p, 0, sizeof(int)));
        count_products<<<blocks(n + 1), nt>>>(at, offsets.p, high.p);
        checked(cudaGetLastError());
        Key count = 0;
        {
            size_t bytes = 0;
            checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, offsets.p, offsets.p, n + 1));
            Buffer<unsigned char> temp(bytes);
            checked(cub::DeviceScan::ExclusiveSum(temp.p, bytes, offsets.p, offsets.p, n + 1));
            checked(cudaMemcpy(&count, offsets.p + n, sizeof(Key), cudaMemcpyDeviceToHost));
        }
        if (count > 120000000 || high.get() > 4096) {
            return false;
        }
        expansion = m + int(count);
        size_t free_bytes = 0, total = 0;
        checked(cudaMemGetInfo(&free_bytes, &total));
        if (size_t(expansion) * 110 > free_bytes / 2) return false;
        Buffer<Key> keys(expansion), reordered(expansion);
        Buffer<int> initial(expansion), indices(expansion), id(expansion);
        Buffer<double> product(expansion);
        Terms terms{id.p, product.p};
        products<<<blocks(std::max(n, m)), nt>>>(at, m, offsets.p, keys.p, initial.p, terms);
        checked(cudaGetLastError());
        {
            size_t bytes = 0;
            checked(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, reordered.p, initial.p,
                                                    indices.p, expansion));
            Buffer<unsigned char> temp(bytes);
            checked(cub::DeviceRadixSort::SortPairs(temp.p, bytes, keys.p, reordered.p, initial.p,
                                                    indices.p, expansion));
        }
        boundaries<<<blocks(expansion), nt>>>(expansion, reordered.p, initial.p);
        checked(cudaGetLastError());
        {
            size_t bytes = 0;
            checked(cub::DeviceScan::InclusiveSum(nullptr, bytes, initial.p, initial.p, expansion));
            Buffer<unsigned char> temp(bytes);
            checked(cub::DeviceScan::InclusiveSum(temp.p, bytes, initial.p, initial.p, expansion));
            checked(cudaMemcpy(&nnz, initial.p + expansion - 1, sizeof(int), cudaMemcpyDeviceToHost));
        }
        if (nnz < m || nnz > expansion) return false;
        rows.allocate(m + 1);
        cols.allocate(nnz);
        segments.allocate(nnz + 1);
        diagonal.allocate(m);
        source.allocate(expansion);
        factors.allocate(expansion);
        values.allocate(nnz);
        Terms sorted{source.p, factors.p};
        gather<<<blocks(expansion + 1), nt>>>(expansion, m, reordered.p, indices.p, initial.p, segments.p,
                                              rows.p, cols.p, terms, sorted, diagonal.p);
        checked(cudaGetLastError());
        wide.allocate(1 + expansion / 64);
        checked(cudaMemset(high.p, 0, sizeof(int)));
        find_wide<<<blocks(nnz), nt>>>(nnz, segments.p, wide.p, high.p);
        checked(cudaGetLastError());
        wide_count = high.get();
        return true;
    }

    void update(const double *metric) {
        Terms terms{source.p, factors.p};
        assemble<false><<<blocks(nnz), nt>>>(nnz, segments.p, wide.p, terms, metric, values.p);
        checked(cudaGetLastError());
        if (wide_count) {
            assemble<true><<<wide_count, nt>>>(nnz, segments.p, wide.p, terms, metric, values.p);
            checked(cudaGetLastError());
        }
    }
};

struct Factor {
    cudssHandle_t handle = nullptr;
    cudssConfig_t config = nullptr;
    cudssData_t data = nullptr;
    cudssMatrix_t A = nullptr, x = nullptr, b = nullptr;
    int64_t estimate[16]{};
    Factor() = default;
    Factor(const Factor &) = delete;

    ~Factor() {
        if (x) cudssMatrixDestroy(x);
        if (b) cudssMatrixDestroy(b);
        if (A) cudssMatrixDestroy(A);
        if (data) cudssDataDestroy(handle, data);
        if (config) cudssConfigDestroy(config);
        if (handle) cudssDestroy(handle);
    }

    void run(int phase) {
        ihpr_time::Span span(phase==CUDSS_PHASE_ANALYSIS ? ihpr_time::Analysis :
            phase==CUDSS_PHASE_SOLVE ? ihpr_time::Linear : ihpr_time::Factor,1,true);
        checked(cudssExecute(handle, phase, config, data, A, x, b)); }

    void setup(const Pattern &p, double *out, double *rhs, bool amd = false) {
        checked(cudssCreate(&handle));
        checked(cudssConfigCreate(&config));
        checked(cudssDataCreate(handle, &data));
        int off = 0;
#if CUDSS_VERSION_MAJOR >= 1
        auto match = CUDSS_MATCHING_ALG_NONE;
        auto order = amd ? CUDSS_REORDERING_ALG_AMD : CUDSS_REORDERING_ALG_NESTED_DISSECTION;
        checked(cudssConfigSet(config, CUDSS_CONFIG_HYBRID_EXECUTE_MODE, &off, sizeof(off)));
        checked(cudssConfigSet(config, CUDSS_CONFIG_HYBRID_MEMORY_MODE, &off, sizeof(off)));
        checked(cudssConfigSet(config, CUDSS_CONFIG_MATCHING_ALG, &match, sizeof(match)));
#else
        // cuDSS 0.7.1 has one CSR index type and separate switches for matching and hybrid memory.
        auto order = amd ? CUDSS_ALG_3 : CUDSS_ALG_DEFAULT;
        checked(cudssConfigSet(config, CUDSS_CONFIG_USE_MATCHING, &off, sizeof(off)));
        checked(cudssConfigSet(config, CUDSS_CONFIG_HYBRID_MODE, &off, sizeof(off)));
        checked(cudssConfigSet(config, CUDSS_CONFIG_HYBRID_EXECUTE_MODE, &off, sizeof(off)));
#endif
        checked(cudssConfigSet(config, CUDSS_CONFIG_REORDERING_ALG, &order, sizeof(order)));
        checked(cudssConfigSet(config, CUDSS_CONFIG_IR_N_STEPS, &off, sizeof(off)));
        checked(cudssMatrixCreateCsr(&A, p.m, p.m, p.nnz, p.rows.p, nullptr, p.cols.p, p.values.p,
#if CUDSS_VERSION_MAJOR >= 1
                                     CUDA_R_32I,
#endif
                                     CUDA_R_32I, CUDA_R_64F, CUDSS_MTYPE_SPD, CUDSS_MVIEW_LOWER,
                                     CUDSS_BASE_ZERO));
        checked(cudssMatrixCreateDn(&x, p.m, 1, p.m, out, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
        checked(cudssMatrixCreateDn(&b, p.m, 1, p.m, rhs, CUDA_R_64F, CUDSS_LAYOUT_COL_MAJOR));
    }

    bool analyze() {
        run(CUDSS_PHASE_ANALYSIS);
        size_t size = 0;
        checked(cudssDataGet(handle, data, CUDSS_DATA_MEMORY_ESTIMATES, estimate, sizeof(estimate), &size));
        if (size < 4 * sizeof(int64_t)) return false;
        size_t remain = 0, total = 0;
        checked(cudaMemGetInfo(&remain, &total));
        return estimate[1] >= 0 && estimate[1] < int64_t(remain / 2) && estimate[1] < (int64_t(18) << 30);
    }

    void factor(bool first) { run(first ? CUDSS_PHASE_FACTORIZATION : CUDSS_PHASE_REFACTORIZATION); }

    void solve() { run(CUDSS_PHASE_SOLVE); }

    int info() {
        // cuDSS is asynchronous. Consume its numerical status only after completion.
        checked(cudaDeviceSynchronize());
        int flag = 0;
        checked(cudssDataGet(handle, data, CUDSS_DATA_INFO, &flag, sizeof(flag), nullptr));
        return flag;
    }
};
} // namespace ihpr_newton::dss
