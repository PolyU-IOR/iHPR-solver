// Cached and uncached ordered update kernels included by scaling.cu.
// Also included directly by the focused GPU regression test.
constexpr int kScalingCooperativeRowThreshold = 256;
constexpr unsigned kScalingFullWarpMask = 0xffffffffu;

__global__ void curtis_reid_log_update_kernel(int m,
                                              const int *rowPtr,
                                              const int *colIndex,
                                              const HPRLP_FLOAT *value,
                                              const HPRLP_FLOAT *neg_log_abs_value,
                                              const HPRLP_FLOAT *other_log_scale,
                                              HPRLP_FLOAT *result,
                                              int max_degree = INT32_MAX) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    const int warp_base = threadIdx.x - lane;
    const int start = row < m ? rowPtr[row] : 0;
    const int end = row < m ? rowPtr[row + 1] : 0;
    const int count = end - start;
    const bool cooperative =
        row < m && count > kScalingCooperativeRowThreshold && count <= max_degree;

    // A warp services only the exceptionally long rows among its 32 ordinary
    // row assignments.  The lanes preload one CSR-order tile, while lane zero
    // performs every addition in the original left-to-right order.  This
    // exposes memory-level parallelism without reassociating the reduction.
    __shared__ HPRLP_FLOAT ordered_terms[numThreads];
    unsigned cooperative_rows =
        __ballot_sync(kScalingFullWarpMask, cooperative);
    while (cooperative_rows != 0u) {
        const int owner_lane = __ffs(cooperative_rows) - 1;
        const int cooperative_row =
            __shfl_sync(kScalingFullWarpMask, row, owner_lane);
        const int cooperative_start =
            __shfl_sync(kScalingFullWarpMask, start, owner_lane);
        const int cooperative_end =
            __shfl_sync(kScalingFullWarpMask, end, owner_lane);
        const int cooperative_count = cooperative_end - cooperative_start;

        HPRLP_FLOAT sum = 0.0;
        for (int base = cooperative_start;
             base < cooperative_end; base += warpSize) {
            const int idx = base + lane;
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

    if (row >= m || cooperative || count > max_degree) {
        return;
    }
    if (count <= 0) {
        result[row] = 0.0;
        return;
    }

    HPRLP_FLOAT sum = 0.0;
    for (int idx = start; idx < end; ++idx) {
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

__global__ void curtis_reid_neg_log_abs_kernel(
    int n, const HPRLP_FLOAT *value, HPRLP_FLOAT *neg_log_abs_value) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        const HPRLP_FLOAT abs_value = fmax(fabs(value[index]), 1e-300);
        neg_log_abs_value[index] = -log(abs_value);
    }
}
