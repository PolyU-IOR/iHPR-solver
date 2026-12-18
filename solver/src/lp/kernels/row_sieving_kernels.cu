#include "row_sieving_kernels.cuh"
#include "backends/detail/update_device_helpers.cuh"
#include "cuda_check.h"

#include <algorithm>

namespace {
constexpr int threads = 256;
int blocks(int n) { return n > 0 ? 1 + (n - 1) / threads : 0; }

// Algorithm 11.2 selects rows from the full reflected product before Y.
// In the fixed-metric API the supplied values are already projected y_bar.
__device__ bool eligible_zero(const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper, int row) {
    if (!lower) return values[row] == 0.0;
    const HPRLP_FLOAT value = values[row];
    return isfinite(value) && value >= lower[row] && value <= upper[row];
}

template<class Offset>
__global__ void candidate_counts_kernel(const Offset *offsets,
    const std::uint8_t *physical_mask, const HPRLP_FLOAT *bar,
    const HPRLP_FLOAT *anchor, unsigned long long *counts, int m,
    const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long candidate_nnz = 0, cached_nnz = 0;
    unsigned long long candidate_retained = 0, cached_retained = 0;
    if (row < m) {
        const bool eligible = anchor[row] == 0.0 && eligible_zero(bar, lower, upper, row);
        const bool cached_eligible = eligible && physical_mask[row] == 0;
        const unsigned long long nnz = static_cast<unsigned long long>(
            offsets[row + 1] - offsets[row]);
        candidate_nnz = eligible ? nnz : 0;
        cached_nnz = cached_eligible ? nnz : 0;
        candidate_retained = eligible ? 0 : 1;
        cached_retained = cached_eligible ? 0 : 1;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        candidate_nnz += __shfl_down_sync(0xffffffffu, candidate_nnz, offset);
        cached_nnz += __shfl_down_sync(0xffffffffu, cached_nnz, offset);
        candidate_retained += __shfl_down_sync(0xffffffffu, candidate_retained, offset);
        cached_retained += __shfl_down_sync(0xffffffffu, cached_retained, offset);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(counts, candidate_nnz);
        atomicAdd(counts + 1, cached_nnz);
        atomicAdd(counts + 2, candidate_retained);
        atomicAdd(counts + 3, cached_retained);
    }
}

__global__ void select_kernel(std::uint8_t *mask, const std::uint8_t *physical_mask,
    const HPRLP_FLOAT *bar, const HPRLP_FLOAT *anchor,
    int *flags, int *changes, int m, bool first, bool all_candidates,
    const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool added = false, removed = false;
    if (row < m) {
        // R only grows inside an epoch. At k0 either legal subset may be
        // chosen, but cached deleted rows must pass the NEW anchor/bar test.
        const bool retain = !eligible_zero(bar, lower, upper, row) || (first
            ? (anchor[row] != 0.0 || (!all_candidates && physical_mask[row] != 0))
            : mask[row] != 0);
        added = retain && physical_mask[row] == 0;
        removed = !retain && physical_mask[row] != 0;
        mask[row] = retain;
        flags[row] = retain ? 1 : 0;
    }
    const unsigned additions = __ballot_sync(0xffffffffu, added);
    const unsigned removals = __ballot_sync(0xffffffffu, removed);
    if ((threadIdx.x & 31) == 0) {
        if (additions) atomicAdd(changes, __popc(additions));
        if (removals) atomicAdd(changes + 1, __popc(removals));
    }
}
__global__ void addition_flags_kernel(const std::uint8_t *mask,
    const std::uint8_t *physical_mask, int *flags, int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m) flags[row] = mask[row] &&
        (physical_mask == nullptr || !physical_mask[row]);
}
__global__ void indices_kernel(const int *flags, const int *offsets,
    int *indices, int m, int base) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    if (flags[row]) indices[base + offsets[row]] = row;
}
template<class Offset>
__global__ void lengths_kernel(const Offset *offsets, const int *indices,
    std::int64_t *lengths, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const int original = indices[row];
        lengths[row + 1] = static_cast<std::int64_t>(offsets[original + 1]) -
            static_cast<std::int64_t>(offsets[original]);
    }
}
__global__ void narrow_kernel(const std::int64_t *in, int *out, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = static_cast<int>(in[i]);
}
__global__ void add_offset_kernel(std::int64_t *offsets, int count,
    std::int64_t base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) offsets[i] += base;
}
template<class SrcOffset, class SrcIndex, class DstOffset, class DstIndex>
__global__ void copy_kernel(const SrcOffset *src_offsets,
    const SrcIndex *src_indices, const HPRLP_FLOAT *src_values,
    const int *selected, const DstOffset *dst_offsets,
    DstIndex *dst_indices, HPRLP_FLOAT *dst_values, int rows) {
    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const int original = selected[r];
        const std::int64_t start = src_offsets[original];
        const std::int64_t end = src_offsets[original + 1];
        const std::int64_t target = dst_offsets[r];
        for (std::int64_t j = start + threadIdx.x; j < end; j += blockDim.x) {
            dst_indices[target + j - start] =
                static_cast<DstIndex>(src_indices[j]);
            dst_values[target + j - start] = src_values[j];
        }
    }
}
template<class SrcOffset, class SrcIndex>
void copy_dispatch(const sparseMatrix *src, const SrcOffset *offsets,
    const SrcIndex *indices, const int *selected, sparseMatrix *dst,
    int begin, cudaStream_t stream) {
    const int count = dst->row - begin;
    const int grid = std::min(count, 65535);
    if (dst->rowPtr64) {
        if (dst->colIndex64)
            copy_kernel<<<grid, threads, 0, stream>>>(offsets, indices,
                src->value, selected + begin, dst->rowPtr64 + begin,
                dst->colIndex64, dst->value, count);
        else
            copy_kernel<<<grid, threads, 0, stream>>>(offsets, indices,
                src->value, selected + begin, dst->rowPtr64 + begin,
                dst->colIndex, dst->value, count);
    } else {
        copy_kernel<<<grid, threads, 0, stream>>>(offsets, indices,
            src->value, selected + begin, dst->rowPtr + begin,
            dst->colIndex, dst->value, count);
    }
}
__global__ void gather_kernel(const HPRLP_FLOAT *y, const int *indices,
    HPRLP_FLOAT *sieved, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) sieved[i] = y[indices[i]];
}
__global__ void x_kernel(HPRLP_FLOAT *x, HPRLP_FLOAT *xhat,
    const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper,
    const std::uint8_t *types, const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *anchor, const HPRLP_FLOAT *aty,
    const HPRLP_FLOAT *params, const HPRLP_FLOAT *factors, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const HPRLP_FLOAT p = aty[j];
    const HPRLP_FLOAT old = x[j];
    const HPRLP_FLOAT candidate = old + params[0] * (p - objective[j]);
    const HPRLP_FLOAT bar = types
        ? hprlp::cuda_kernels::detail::project_x_with_bounds(
              candidate, lower[j], upper[j], types[j])
        : fmin(upper[j], fmax(lower[j], candidate));
    const HPRLP_FLOAT reflected = 2.0 * bar - old;
    xhat[j] = reflected;
    x[j] = factors[1] * reflected + factors[0] * anchor[j];
}
__global__ void y_kernel(HPRLP_FLOAT *y, HPRLP_FLOAT *sieved,
    const int *indices, const HPRLP_FLOAT *ax,
    const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper,
    const std::uint8_t *types, const HPRLP_FLOAT *anchor,
    const HPRLP_FLOAT *params, const HPRLP_FLOAT *factors, int retained) {
    const int selected = blockIdx.x * blockDim.x + threadIdx.x;
    if (selected >= retained) return;
    const int row = indices[selected];
    const HPRLP_FLOAT current = y[row];
    HPRLP_FLOAT bar = 0.0;
    {
        const HPRLP_FLOAT value = ax[selected] - params[1] * current;
        const HPRLP_FLOAT delta = types
            ? hprlp::cuda_kernels::detail::project_y_delta(
                  value, lower[row], upper[row], types[row])
            : fmax(lower[row] - value, fmin(upper[row] - value, 0.0));
        bar = params[2] * delta;
    }
    const HPRLP_FLOAT updated = factors[1] * (2.0 * bar - current) +
        factors[0] * anchor[row];
    y[row] = updated;
    sieved[selected] = updated;
}
}  // namespace

void hprlp_row_count_candidates(const sparseMatrix *source,
    const std::uint8_t *physical_mask, const HPRLP_FLOAT *bar,
    const HPRLP_FLOAT *anchor, unsigned long long *counts, cudaStream_t stream,
    const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper) {
    if (source->row > 0) {
        if (source->rowPtr64)
            candidate_counts_kernel<<<blocks(source->row), threads, 0, stream>>>(
                source->rowPtr64, physical_mask, bar, anchor, counts, source->row, lower, upper);
        else
            candidate_counts_kernel<<<blocks(source->row), threads, 0, stream>>>(
                source->rowPtr, physical_mask, bar, anchor, counts, source->row, lower, upper);
    }
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_select(std::uint8_t *mask, const std::uint8_t *physical_mask,
    const HPRLP_FLOAT *bar, const HPRLP_FLOAT *anchor,
    int *flags, int *changes, int m, bool first, bool all_candidates,
    cudaStream_t stream, const HPRLP_FLOAT *lower, const HPRLP_FLOAT *upper) {
    if (m > 0) select_kernel<<<blocks(m), threads, 0, stream>>>(
        mask, physical_mask, bar, anchor, flags, changes, m, first, all_candidates,
        lower, upper);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_mark_additions(const std::uint8_t *mask,
    const std::uint8_t *physical_mask, int *flags, int m, cudaStream_t stream) {
    if (m > 0) addition_flags_kernel<<<blocks(m), threads, 0, stream>>>(
        mask, physical_mask, flags, m);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_scatter_indices(const int *flags, const int *offsets,
    int *indices, int m, int base, cudaStream_t stream) {
    if (m > 0) indices_kernel<<<blocks(m), threads, 0, stream>>>(
        flags, offsets, indices, m, base);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_add_offset(std::int64_t *offsets, int count,
    std::int64_t base, cudaStream_t stream) {
    if (count > 0 && base != 0) add_offset_kernel<<<blocks(count), threads, 0, stream>>>(
        offsets, count, base);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_lengths(const sparseMatrix *src, const int *indices,
    std::int64_t *lengths, int rows, cudaStream_t stream) {
    CUDA_CHECK(cudaMemsetAsync(lengths, 0, sizeof(std::int64_t), stream));
    if (rows > 0) {
        if (src->rowPtr64) lengths_kernel<<<blocks(rows), threads, 0, stream>>>(
            src->rowPtr64, indices, lengths, rows);
        else lengths_kernel<<<blocks(rows), threads, 0, stream>>>(
            src->rowPtr, indices, lengths, rows);
    }
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_narrow_offsets(const std::int64_t *in, int *out,
    int count, cudaStream_t stream) {
    if (count > 0) narrow_kernel<<<blocks(count), threads, 0, stream>>>(in, out, count);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_copy_csr(const sparseMatrix *src, const int *indices,
    sparseMatrix *out, int begin, cudaStream_t stream) {
    if (out->row <= begin || out->numElements == 0) return;
    if (src->rowPtr64) {
        if (src->colIndex64) copy_dispatch(src, src->rowPtr64,
            src->colIndex64, indices, out, begin, stream);
        else copy_dispatch(src, src->rowPtr64, src->colIndex, indices, out, begin, stream);
    } else {
        if (src->colIndex64) copy_dispatch(src, src->rowPtr,
            src->colIndex64, indices, out, begin, stream);
        else copy_dispatch(src, src->rowPtr, src->colIndex, indices, out, begin, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_gather_y(const HPRLP_FLOAT *y, const int *indices,
    HPRLP_FLOAT *out, int count, cudaStream_t stream) {
    if (count > 0) gather_kernel<<<blocks(count), threads, 0, stream>>>(
        y, indices, out, count);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_update_x(HPRLP_workspace_gpu *ws,
    const HPRLP_FLOAT *aty) {
    if (ws->n > 0) x_kernel<<<blocks(ws->n), threads, 0, ws->stream>>>(
        ws->x, ws->x_hat, ws->l, ws->u, ws->x_bound_type, ws->c,
        ws->last_x, aty,
        ws->Halpern_params, ws->halpern_factors, ws->n);
    CUDA_CHECK(cudaGetLastError());
}
void hprlp_row_update_y(HPRLP_workspace_gpu *ws, const int *indices,
    const HPRLP_FLOAT *ax, HPRLP_FLOAT *sieved, int retained) {
    if (retained > 0) y_kernel<<<blocks(retained), threads, 0, ws->stream>>>(
        ws->y, sieved, indices, ax, ws->AL, ws->AU, ws->y_bound_type,
        ws->last_y, ws->Halpern_params, ws->halpern_factors, retained);
    CUDA_CHECK(cudaGetLastError());
}
