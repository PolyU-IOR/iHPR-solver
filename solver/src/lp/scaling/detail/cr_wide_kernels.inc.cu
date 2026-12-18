template <typename ColumnIndex>
__global__ void curtis_reid_log_update_kernel64(int m,
                                              const std::int64_t *rowPtr,
                                              const ColumnIndex *colIndex,
                                              const HPRLP_FLOAT *value,
                                              const HPRLP_FLOAT *neg_log_abs_value,
                                              const HPRLP_FLOAT *other_log_scale,
                                              HPRLP_FLOAT *result) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    const int warp_base = threadIdx.x - lane;
    const std::int64_t start = row < m ? rowPtr[row] : 0;
    const std::int64_t end = row < m ? rowPtr[row + 1] : 0;
    const std::int64_t count = end - start;
    const bool cooperative =
        row < m && count > kScalingCooperativeRowThreshold;

    // A warp services only the exceptionally long rows among its 32 ordinary
    // row assignments.  The lanes preload one CSR-order tile, while lane zero
    // performs every addition in the original left-to-right order.  This
    // exposes memory-level parallelism without reassociating the reduction.
    __shared__ HPRLP_FLOAT ordered_terms[HPRLP_NUM_THREADS];
    unsigned cooperative_rows =
        __ballot_sync(kScalingFullWarpMask, cooperative);
    while (cooperative_rows != 0u) {
        const int owner_lane = __ffs(cooperative_rows) - 1;
        const int cooperative_row =
            __shfl_sync(kScalingFullWarpMask, row, owner_lane);
        const std::int64_t cooperative_start =
            __shfl_sync(kScalingFullWarpMask, start, owner_lane);
        const std::int64_t cooperative_end =
            __shfl_sync(kScalingFullWarpMask, end, owner_lane);
        const std::int64_t cooperative_count = cooperative_end - cooperative_start;

        HPRLP_FLOAT sum = 0.0;
        for (std::int64_t base = cooperative_start;
             base < cooperative_end; base += warpSize) {
            const std::int64_t idx = base + lane;
            HPRLP_FLOAT ordered_term = 0.0;
            if (idx < cooperative_end) {
                HPRLP_FLOAT term;
                if (neg_log_abs_value != nullptr) {
                    term = neg_log_abs_value[idx];
                } else {
                    const HPRLP_FLOAT abs_value =
                        fmax(fabs(value[idx]), 1e-300);
                    term = -log(abs_value);
                }
                ordered_term =
                    term - other_log_scale[colIndex[idx]];
            }
            ordered_terms[threadIdx.x] = ordered_term;
            __syncwarp(kScalingFullWarpMask);

            if (lane == 0) {
                const int tile_count =
                    cooperative_end - base < warpSize
                        ? cooperative_end - base
                        : warpSize;
                for (int offset = 0; offset < tile_count; ++offset) {
                    sum += ordered_terms[warp_base + offset];
                }
            }
            __syncwarp(kScalingFullWarpMask);
        }
        if (lane == 0) {
            result[cooperative_row] =
                sum / static_cast<HPRLP_FLOAT>(cooperative_count);
        }
        cooperative_rows &= cooperative_rows - 1u;
    }

    if (row >= m || cooperative) {
        return;
    }
    if (count <= 0) {
        result[row] = 0.0;
        return;
    }

    HPRLP_FLOAT sum = 0.0;
    for (std::int64_t idx = start; idx < end; ++idx) {
        HPRLP_FLOAT term;
        if (neg_log_abs_value != nullptr) {
            term = neg_log_abs_value[idx];
        } else {
            const HPRLP_FLOAT abs_value = fmax(fabs(value[idx]), 1e-300);
            term = -log(abs_value);
        }
        // Cached and uncached execution converge here so the subtraction and
        // row accumulation use one compiled instruction sequence.
        sum += term - other_log_scale[colIndex[idx]];
    }

    result[row] = sum / static_cast<HPRLP_FLOAT>(count);
}

template <typename ColumnIndex>
__global__ void apply_curtis_reid_csr_kernel64(
    int rows, const std::int64_t *row_ptr, const ColumnIndex *col_index,
    HPRLP_FLOAT *values, const HPRLP_FLOAT *row_scale,
    const HPRLP_FLOAT *col_scale) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    const std::int64_t start = row < rows ? row_ptr[row] : 0;
    const std::int64_t end = row < rows ? row_ptr[row + 1] : 0;
    const bool cooperative =
        row < rows && end - start > kScalingCooperativeRowThreshold;

    unsigned cooperative_rows =
        __ballot_sync(kScalingFullWarpMask, cooperative);
    while (cooperative_rows != 0u) {
        const int owner_lane = __ffs(cooperative_rows) - 1;
        const int cooperative_row =
            __shfl_sync(kScalingFullWarpMask, row, owner_lane);
        const std::int64_t cooperative_start =
            __shfl_sync(kScalingFullWarpMask, start, owner_lane);
        const std::int64_t cooperative_end =
            __shfl_sync(kScalingFullWarpMask, end, owner_lane);
        const HPRLP_FLOAT row_factor = row_scale[cooperative_row];

        for (std::int64_t index = cooperative_start + lane;
             index < cooperative_end; index += warpSize) {
            values[index] *=
                row_factor * col_scale[col_index[index]];
        }
        __syncwarp(kScalingFullWarpMask);
        cooperative_rows &= cooperative_rows - 1u;
    }

    if (row >= rows || cooperative) {
        return;
    }
    const HPRLP_FLOAT row_factor = row_scale[row];
    for (std::int64_t index = start; index < end; ++index) {
        values[index] *= row_factor * col_scale[col_index[index]];
    }
}


__global__ void curtis_reid_neg_log_abs_kernel64(
    std::size_t n, const HPRLP_FLOAT *value,
    HPRLP_FLOAT *neg_log_abs_value) {
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = first; index < n; index += stride) {
        const HPRLP_FLOAT abs_value = fmax(fabs(value[index]), 1e-300);
        neg_log_abs_value[index] = -log(abs_value);
    }
}


void launch_cr_reference_update(const sparseMatrix *matrix,
        const HPRLP_FLOAT *cache, const HPRLP_FLOAT *other_scale,
        HPRLP_FLOAT *result) {
    if (matrix->row <= 0) return;
    if (hprlp_sparse_has_64bit_offsets(matrix)) {
        if (hprlp_sparse_has_64bit_column_indices(matrix)) {
            curtis_reid_log_update_kernel64<<<HPRLP_NUM_BLOCKS(matrix->row), HPRLP_NUM_THREADS>>>(
                matrix->row, matrix->rowPtr64, matrix->colIndex64,
                matrix->value, cache, other_scale, result);
        } else {
            curtis_reid_log_update_kernel64<<<HPRLP_NUM_BLOCKS(matrix->row), HPRLP_NUM_THREADS>>>(
                matrix->row, matrix->rowPtr64, matrix->colIndex,
                matrix->value, cache, other_scale, result);
        }
    } else {
        curtis_reid_log_update_kernel<<<HPRLP_NUM_BLOCKS(matrix->row), HPRLP_NUM_THREADS>>>(
            matrix->row, matrix->rowPtr, matrix->colIndex,
            matrix->value, cache, other_scale, result);
    }
}
