// Copyright (c) 2026 Kaihuang Chen, Jiawei Lu, Defeng Sun, Yancheng Yuan, Guojun Zhang, Xiangyu Zhang, Xinyuan Zhao
// SPDX-License-Identifier: MIT

#include "gpu_preprocessor/lp/presolve/transpose64.hpp"
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <climits>
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>

namespace gpu_preprocessor::lp::presolve {
namespace {
void ck(cudaError_t e) {
    if(e == cudaErrorMemoryAllocation) throw TransposeOutOfMemory();
    if(e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void ck(cusparseStatus_t e) { if(e != CUSPARSE_STATUS_SUCCESS) throw std::runtime_error("64-bit transpose cuSPARSE error " + std::to_string(e)); }
struct Buffer {
    void* p=nullptr; size_t capacity=0;
    void reserve(size_t n) { if(n>capacity) {
        void* q=nullptr; ck(cudaMallocAsync(&q,n,0));
        const auto status=p ? cudaFreeAsync(p,0) : cudaSuccess;
        if(status!=cudaSuccess) { cudaFreeAsync(q,0); ck(status); }
        p=q; capacity=n;
    } }
    // Allocation, cuSPARSE/CUB work and kernels all use stream 0. A plain
    // cudaFree does not wait for users of a cudaMallocAsync allocation.
    void reset() noexcept { if(p) cudaFreeAsync(p,0); p=nullptr; capacity=0; }
    ~Buffer() { reset(); }
};
struct Workspace {
    int device=-1; cusparseHandle_t handle=nullptr;
    Buffer rows, cols, scratch;
    Workspace() { ck(cudaGetDevice(&device)); ck(cusparseCreate(&handle)); }
    ~Workspace() { int old=-1; cudaGetDevice(&old); cudaSetDevice(device);
        // Enqueue frees on the owning device before restoring the caller's device.
        rows.reset(); cols.reset(); scratch.reset();
        cusparseDestroy(handle); cudaSetDevice(old); }
};
__global__ void narrow_ptr(const NnzOffset* src,int* dst,NnzOffset n,NnzOffset base) {
    for(std::int64_t i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::int64_t(gridDim.x)*blockDim.x) dst[i]=int(src[i]-base);
}
__global__ void widen_ptr(const int* src,NnzOffset* dst,NnzOffset n) {
    for(std::int64_t i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::int64_t(gridDim.x)*blockDim.x) dst[i]=src[i];
}
__global__ void histogram(const int* cols,NnzOffset nnz,NnzOffset* ptr) {
    for(std::int64_t p=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;p<nnz;p+=std::int64_t(gridDim.x)*blockDim.x) atomicAdd(ptr+cols[p],NnzOffset(1));
}
__global__ void append_dense_chunk(const int* ptr,const int* rows,const double* vals,
    NnzOffset* next,int* out_rows,double* out_vals,int n,int first_row) {
    for(std::int64_t col=blockIdx.x;col<n;col+=gridDim.x) {
        NnzOffset base=next[col];
        for(std::int64_t p=std::int64_t(ptr[col])+threadIdx.x;p<ptr[col+1];p+=blockDim.x) {
            NnzOffset q=base+p-ptr[col]; out_rows[q]=rows[p]+first_row;out_vals[q]=vals[p];
        }
        __syncthreads();
        if(threadIdx.x==0) next[col]=base + (ptr[col + 1] - ptr[col]);
        __syncthreads();
    }
}

// Consecutive lanes own consecutive short columns. For a long column the
// entire warp copies its entries, preserving the order within every chunk.
__global__ void append_chunk(const int* ptr, const int* rows, const double* vals,
                             NnzOffset* next, int* out_rows, double* out_vals,
                             int n, int first_row) {
    const int lane = threadIdx.x % 32;
    const auto thread = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto stride = std::int64_t(gridDim.x) * blockDim.x;
    for (auto tile = thread - lane; tile < n; tile += stride) {
        const auto col = tile + lane;
        const int begin = col < n ? ptr[col] : 0;
        const int end = col < n ? ptr[col + 1] : 0;
        const int length = end - begin;
        const NnzOffset base = length ? next[col] : 0;
        if (length <= 32) {
            for (int k = 0; k < length; ++k) {
                out_rows[base + k] = rows[begin + k] + first_row;
                out_vals[base + k] = vals[begin + k];
            }
        }
        auto mask = __ballot_sync(0xffffffffu, length > 32);
        while (mask) {
            const int owner = __ffs(mask) - 1;
            const int start = __shfl_sync(0xffffffffu, begin, owner);
            const int count = __shfl_sync(0xffffffffu, length, owner);
            const NnzOffset dest = __shfl_sync(0xffffffffu, base, owner);
            for (std::int64_t k = lane; k < count; k += 32) {
                out_rows[dest + k] = rows[start + k] + first_row;
                out_vals[dest + k] = vals[start + k];
            }
            mask &= mask - 1;
        }
        if (length) next[col] = base + length;
    }
}

// For a wide matrix, a column commonly has only a few entries. Scatter
// (source row, source offset) keys into its slice, then sort within each
// column. The offset breaks ties in original order for duplicate coordinates.
constexpr int direct_column_limit = 1024;

__global__ void check_transpose_degree(const NnzOffset* counts, int n, int* oversized) {
    const auto col = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (__syncthreads_or(col < n && counts[col] > direct_column_limit) && threadIdx.x == 0)
        atomicExch(oversized, 1);
}

__device__ int row_containing(const NnzOffset* ptr, NnzOffset p, int lo, int hi) {
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (ptr[mid + 1] <= p) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void scatter_transpose_keys(DeviceCsrMatrix source, DeviceCsrMatrix out) {
    const auto first = std::int64_t(blockIdx.x) * blockDim.x;
    const auto p = first + threadIdx.x;
    __shared__ int row_bounds[2];
    if (threadIdx.x < 2) {
        const auto last = min(first + blockDim.x, std::int64_t(source.nnz)) - 1;
        row_bounds[threadIdx.x] = row_containing(source.rowPtr, threadIdx.x ? last : first, 0, source.rows);
    }
    __syncthreads();
    if (p >= source.nnz) return;
    const int row = row_containing(source.rowPtr, p, row_bounds[0], row_bounds[1]);
    // Counting backward consumes the column ends and leaves its final CSR
    // start offsets in place. The untouched sentinel is the total nnz.
    const auto slot = atomicAdd(&out.rowPtr[source.colVal[p]], NnzOffset{-1}) - 1;
    const auto key = (static_cast<long long>(row) << 32) | static_cast<unsigned>(p);
    out.nzVal[slot] = __longlong_as_double(key);
}

__device__ void sort_pair(long long& a, long long& b) {
    const auto smaller = min(a, b);
    b = max(a, b);
    a = smaller;
}

__global__ void sort_transpose_columns(DeviceCsrMatrix out, const double* source_values) {
    const auto col = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= out.rows) return;
    const auto first = out.rowPtr[col];
    const int length = static_cast<int>(out.rowPtr[col + 1] - first);
    if (length <= 4) {
        long long keys[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            keys[i] = i < length ? __double_as_longlong(out.nzVal[first + i]) : LLONG_MAX;
        sort_pair(keys[0], keys[1]);
        sort_pair(keys[2], keys[3]);
        sort_pair(keys[0], keys[2]);
        sort_pair(keys[1], keys[3]);
        sort_pair(keys[1], keys[2]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < length) {
                out.colVal[first + i] = static_cast<int>(keys[i] >> 32);
                out.nzVal[first + i] = source_values[static_cast<unsigned>(keys[i])];
            }
        }
        return;
    }
    // Sort the bounded tail in-place. Gapped insertion avoids a quadratic
    // walk over each long, reverse-ordered column.
    int gap = 1;
    while (gap < length / 3) gap = 3 * gap + 1;
    for (; gap; gap /= 3) {
        for (int i = gap; i < length; ++i) {
            const auto key = __double_as_longlong(out.nzVal[first + i]);
            int j = i;
            while (j >= gap && __double_as_longlong(out.nzVal[first + j - gap]) > key) {
                out.nzVal[first + j] = out.nzVal[first + j - gap];
                j -= gap;
            }
            out.nzVal[first + j] = __longlong_as_double(key);
        }
    }
    for (int i = 0; i < length; ++i) {
        const auto key = __double_as_longlong(out.nzVal[first + i]);
        out.colVal[first + i] = static_cast<int>(key >> 32);
        out.nzVal[first + i] = source_values[static_cast<unsigned>(key)];
    }
}

int blocks(std::int64_t n) { return int(std::min<std::int64_t>(65535,(n+255)/256)); }
void transpose_chunk(Workspace& w,int m,int n,NnzOffset nnz,const NnzOffset* ptr,NnzOffset base,
 const int* cols,const double* vals,int* out_rows,double* out_vals) {
    if(nnz>INT32_MAX) throw std::length_error("transpose chunk exceeds int32");
    w.rows.reserve(checked_nnz_bytes(NnzOffset(m)+1,sizeof(int)));
    w.cols.reserve(checked_nnz_bytes(NnzOffset(n)+1,sizeof(int)));
    auto* rp=static_cast<int*>(w.rows.p); auto* cp=static_cast<int*>(w.cols.p);
    narrow_ptr<<<blocks(NnzOffset(m)+1),256>>>(ptr,rp,NnzOffset(m)+1,base); ck(cudaGetLastError());
    size_t bytes=0;
    ck(cusparseCsr2cscEx2_bufferSize(w.handle,m,n,int(nnz),vals,rp,cols,out_vals,cp,out_rows,
       CUDA_R_64F,CUSPARSE_ACTION_NUMERIC,CUSPARSE_INDEX_BASE_ZERO,CUSPARSE_CSR2CSC_ALG1,&bytes));
    w.scratch.reserve(bytes);
    ck(cusparseCsr2cscEx2(w.handle,m,n,int(nnz),vals,rp,cols,out_vals,cp,out_rows,
       CUDA_R_64F,CUSPARSE_ACTION_NUMERIC,CUSPARSE_INDEX_BASE_ZERO,CUSPARSE_CSR2CSC_ALG1,w.scratch.p));
}

DeviceCsrMatrix transpose_in_chunks(const DeviceCsrMatrix& a, NnzOffset chunk_limit) {
    static thread_local std::unique_ptr<Workspace> cached;
    int device; ck(cudaGetDevice(&device));
    if(!cached || cached->device!=device) cached=std::make_unique<Workspace>();
    Workspace& w=*cached;
    DeviceCsrMatrix out; out.rows=a.cols;out.cols=a.rows;out.nnz=a.nnz;
    try {
        ck(cudaMallocAsync(&out.rowPtr,checked_nnz_bytes(NnzOffset(out.rows)+1,sizeof(NnzOffset)),0));
        if(a.nnz==0) { ck(cudaMemsetAsync(out.rowPtr,0,checked_nnz_bytes(NnzOffset(out.rows)+1,sizeof(NnzOffset)),0));return out; }
        ck(cudaMallocAsync(&out.colVal,checked_nnz_bytes(a.nnz,sizeof(int)),0));
        ck(cudaMallocAsync(&out.nzVal,checked_nnz_bytes(a.nnz,sizeof(double)),0));
        if(a.nnz<=chunk_limit) {
            transpose_chunk(w,a.rows,a.cols,a.nnz,a.rowPtr,0,a.colVal,a.nzVal,out.colVal,out.nzVal);
            widen_ptr<<<blocks(NnzOffset(out.rows)+1),256>>>(static_cast<int*>(w.cols.p),out.rowPtr,NnzOffset(out.rows)+1);
        } else {
            std::vector<NnzOffset> host_ptr(size_t(a.rows)+1);
            ck(cudaMemcpy(host_ptr.data(),a.rowPtr,host_ptr.size()*sizeof(NnzOffset),cudaMemcpyDeviceToHost));
            if(host_ptr.front()!=0 || host_ptr.back()!=a.nnz || !std::is_sorted(host_ptr.begin(),host_ptr.end()))
                throw std::invalid_argument("invalid CSR offsets for transpose");
            ck(cudaMemsetAsync(out.rowPtr,0,checked_nnz_bytes(NnzOffset(out.rows)+1,sizeof(NnzOffset)),0));
            histogram<<<blocks(a.nnz),256>>>(a.colVal,a.nnz,out.rowPtr);
            // The packed key uses 32 bits for the source offset. Wider
            // offsets and high-degree columns retain the cuSPARSE path.
            bool direct = a.nnz <= INT32_MAX && a.nnz <= 4LL * a.cols;
            if (direct) {
                Buffer flag;
                flag.reserve(sizeof(int));
                ck(cudaMemsetAsync(flag.p, 0, sizeof(int), 0));
                check_transpose_degree<<<checked_launch_blocks(a.cols, 256), 256>>>(
                    out.rowPtr, a.cols, static_cast<int*>(flag.p));
                int oversized = 0;
                ck(cudaMemcpy(&oversized, flag.p, sizeof(int), cudaMemcpyDeviceToHost));
                direct = !oversized;
            }
            Buffer scan;
            size_t bytes = 0;
            const auto count = NnzOffset(out.rows) + 1;
            if (direct) {
                ck(cub::DeviceScan::InclusiveSum(nullptr, bytes, out.rowPtr, out.rowPtr, count));
                scan.reserve(bytes);
                ck(cub::DeviceScan::InclusiveSum(scan.p, bytes, out.rowPtr, out.rowPtr, count));
                scatter_transpose_keys<<<checked_launch_blocks(a.nnz, 256), 256>>>(a, out);
                sort_transpose_columns<<<checked_launch_blocks(a.cols, 256), 256>>>(out, a.nzVal);
                ck(cudaGetLastError());
                return out;
            }
            ck(cub::DeviceScan::ExclusiveSum(nullptr, bytes, out.rowPtr, out.rowPtr, count));
            scan.reserve(bytes);
            ck(cub::DeviceScan::ExclusiveSum(scan.p, bytes, out.rowPtr, out.rowPtr, count));
            Buffer cursor,chunk_rows,chunk_values;
            cursor.reserve(checked_nnz_bytes(a.cols,sizeof(NnzOffset)));
            ck(cudaMemcpyAsync(cursor.p,out.rowPtr,checked_nnz_bytes(a.cols,sizeof(NnzOffset)),cudaMemcpyDeviceToDevice,0));
            std::vector<int> chunk_ends;
            NnzOffset max_count = 0;
            for (int first = 0; first < a.rows;) {
                const auto it = std::upper_bound(host_ptr.begin() + first + 1, host_ptr.end(),
                                                 std::int64_t(host_ptr[first]) + chunk_limit);
                const int end = std::max(first + 1, static_cast<int>((it - host_ptr.begin()) - 1));
                const NnzOffset count = host_ptr[end] - host_ptr[first];
                if (count > INT32_MAX) throw std::length_error("single CSR row exceeds int32 dimension bound");
                max_count = std::max(max_count, count);
                chunk_ends.push_back(end);
                first = end;
            }
            chunk_rows.reserve(checked_nnz_bytes(max_count, sizeof(int)));
            chunk_values.reserve(checked_nnz_bytes(max_count, sizeof(double)));
            int first = 0;
            for (const int end : chunk_ends) {
                const NnzOffset begin = host_ptr[first], count = host_ptr[end] - begin;
                if(count) {
                    transpose_chunk(w,end-first,a.cols,count,a.rowPtr+first,begin,a.colVal+begin,a.nzVal+begin,
                        static_cast<int*>(chunk_rows.p),static_cast<double*>(chunk_values.p));
                    const auto* ptr = static_cast<int*>(w.cols.p);
                    const auto* row = static_cast<int*>(chunk_rows.p);
                    const auto* val = static_cast<double*>(chunk_values.p);
                    auto* next = static_cast<NnzOffset*>(cursor.p);
                    if (count > 32LL * a.cols) {
                        append_dense_chunk<<<std::min(a.cols, 65535),256>>>(ptr,row,val,next,out.colVal,out.nzVal,a.cols,first);
                    } else {
                        append_chunk<<<blocks(a.cols),256>>>(ptr,row,val,next,out.colVal,out.nzVal,a.cols,first);
                    }
                }
                first=end;
            }
        }
        ck(cudaGetLastError());return out;
    } catch(...) {
        // Earlier work can still be queued when a later allocation/call fails.
        if(out.rowPtr) cudaFreeAsync(out.rowPtr,0);
        if(out.colVal) cudaFreeAsync(out.colVal,0);
        if(out.nzVal) cudaFreeAsync(out.nzVal,0);
        throw;
    }
}
} // namespace

DeviceCsrMatrix transpose_csr64(const DeviceCsrMatrix& a) {
    // Keep each cuSPARSE call below its signed-count boundary.
    return transpose_in_chunks(a, NnzOffset{1} << 27);
}

}
