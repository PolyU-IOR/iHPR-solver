// Included only by src/solver/sieving/col_sieving.cu; never compile separately.
// Column epoch candidates and monotone mask release.

__device__ std::uint8_t epoch_candidate_mask(
    HPRLP_FLOAT anchor, HPRLP_FLOAT projected,
    HPRLP_FLOAT lower, HPRLP_FLOAT upper) {
    if (projected != anchor) return HPRLP_XBAR_INTERIOR;
    return isfinite(lower) && anchor == lower ? HPRLP_XBAR_AT_LOWER
        : (isfinite(upper) && anchor == upper ? HPRLP_XBAR_AT_UPPER
                                             : HPRLP_XBAR_INTERIOR);
}

template <typename Offset>
__global__ void count_epoch_candidates_kernel(
    const std::uint8_t *old_mask, const HPRLP_FLOAT *anchor,
    const HPRLP_FLOAT *projected, const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper, const Offset *column_ptr,
    unsigned long long *counts, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long candidate_nnz = 0, retained_nnz = 0, added = 0;
    if (j < n && epoch_candidate_mask(anchor[j], projected[j], lower[j],
                                      upper[j]) != HPRLP_XBAR_INTERIOR) {
        candidate_nnz = static_cast<unsigned long long>(column_ptr[j + 1] - column_ptr[j]);
        if (old_mask[j] != HPRLP_XBAR_INTERIOR) retained_nnz = candidate_nnz;
        else added = 1;
    }
    for (int offset = 16; offset; offset >>= 1) {
        candidate_nnz += __shfl_down_sync(0xffffffffu, candidate_nnz, offset);
        retained_nnz += __shfl_down_sync(0xffffffffu, retained_nnz, offset);
        added += __shfl_down_sync(0xffffffffu, added, offset);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(counts, candidate_nnz);
        atomicAdd(counts + 1, retained_nnz);
        atomicAdd(counts + 2, added);
    }
}

__global__ void select_epoch_candidates_kernel(
    std::uint8_t *mask, const HPRLP_FLOAT *anchor,
    const HPRLP_FLOAT *projected, const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper, HPRLP_FLOAT *x, HPRLP_FLOAT *x_hat,
    HPRLP_FLOAT *x_temp, bool select_all_candidates, bool record_delta,
    int *changed_count, int *free_count_by_warp, int *delta_count,
    int *delta_indices, std::uint8_t *delta_old_mask, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    int free_count = 0;
    if (j < n) {
        const std::uint8_t previous = mask[j];
        const std::uint8_t candidate = epoch_candidate_mask(
            anchor[j], projected[j], lower[j], upper[j]);
        const std::uint8_t selected = select_all_candidates ||
            previous != HPRLP_XBAR_INTERIOR ? candidate : HPRLP_XBAR_INTERIOR;
        const bool was_fixed = previous != HPRLP_XBAR_INTERIOR;
        const bool now_fixed = selected != HPRLP_XBAR_INTERIOR;
        if (was_fixed != now_fixed) atomicAdd(changed_count, 1);
        if (was_fixed && !now_fixed && record_delta) {
            const int slot = atomicAdd(delta_count, 1);
            delta_indices[slot] = j;
            delta_old_mask[slot] = previous;
        }
        mask[j] = selected;
        if (now_fixed) {
            // k0 starts at its anchor; an unchanged projection must preserve
            // the fixed-coordinate invariant despite Halpern rounding.
            x[j] = anchor[j];
            x_hat[j] = anchor[j];
            x_temp[j] = 0.0;
        }
        free_count = now_fixed ? 0 : 1;
    }
    for (int offset = 16; offset; offset >>= 1)
        free_count += __shfl_down_sync(0xffffffffu, free_count, offset);
    if ((threadIdx.x & 31) == 0 && j < n)
        free_count_by_warp[j >> 5] = free_count;
}

__global__ void initialize_epoch_x_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *anchor,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int *free_count_by_warp,
    int *changed_count,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    int free_count = 0;
    if (index < n) {
        const HPRLP_FLOAT value = anchor[index];
        const std::uint8_t selected =
            isfinite(lower[index]) && value == lower[index]
                ? HPRLP_XBAR_AT_LOWER
                : (isfinite(upper[index]) && value == upper[index]
                    ? HPRLP_XBAR_AT_UPPER : HPRLP_XBAR_INTERIOR);
        if (mask[index] != selected) atomicAdd(changed_count, 1);
        mask[index] = selected;
        free_count = selected == HPRLP_XBAR_INTERIOR ? 1 : 0;
    }
    constexpr unsigned full_mask = 0xffffffffu;
    free_count += __shfl_down_sync(full_mask, free_count, 16);
    free_count += __shfl_down_sync(full_mask, free_count, 8);
    free_count += __shfl_down_sync(full_mask, free_count, 4);
    free_count += __shfl_down_sync(full_mask, free_count, 2);
    free_count += __shfl_down_sync(full_mask, free_count, 1);
    if ((threadIdx.x & 31) == 0 && index < n) {
        free_count_by_warp[index >> 5] = free_count;
    }
}

__global__ void release_epoch_x_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *x_bar,
    const HPRLP_FLOAT *anchor,
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    HPRLP_FLOAT *x_temp,
    int *changed_count,
    int *free_count_by_warp,
    int *delta_count,
    int *delta_indices,
    std::uint8_t *delta_old_mask,
    bool record_delta,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    int free_count = 0;
    if (index < n) {
        const std::uint8_t old_mask = mask[index];
        if (old_mask != HPRLP_XBAR_INTERIOR) {
            if (x_bar[index] != anchor[index]) {
                // A jump to the opposite bound also releases this column.
                // An epoch never changes which anchor a fixed column uses.
                mask[index] = HPRLP_XBAR_INTERIOR;
                atomicAdd(changed_count, 1);
                if (record_delta) {
                    const int slot = atomicAdd(delta_count, 1);
                    delta_indices[slot] = index;
                    delta_old_mask[slot] = old_mask;
                }
            } else {
                // This coordinate is identically the anchor in the exact
                // recurrence. Preserve that invariant through Halpern rounding.
                x[index] = anchor[index];
                x_hat[index] = anchor[index];
                x_temp[index] = 0.0;
            }
        }
        free_count = mask[index] == HPRLP_XBAR_INTERIOR ? 1 : 0;
    }
    constexpr unsigned full_mask = 0xffffffffu;
    free_count += __shfl_down_sync(full_mask, free_count, 16);
    free_count += __shfl_down_sync(full_mask, free_count, 8);
    free_count += __shfl_down_sync(full_mask, free_count, 4);
    free_count += __shfl_down_sync(full_mask, free_count, 2);
    free_count += __shfl_down_sync(full_mask, free_count, 1);
    if ((threadIdx.x & 31) == 0 && index < n) {
        free_count_by_warp[index >> 5] = free_count;
    }
}

// Fast full kernels always store accepted X, but some omit canonical x_hat.
// With a retained zero anchor, the previous X is zero and the Halpern weight
// on the reflection is >= 1/2, so accepted X == 0 implies projected X == 0.
// Nonzero anchors are conservatively released (Algorithm 3.1 allows subsets).
__global__ void release_fast_epoch_mask_kernel(
    std::uint8_t *mask, const HPRLP_FLOAT *x,
    const HPRLP_FLOAT *anchor, int *changed_count, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const bool released = j < n && mask[j] != HPRLP_XBAR_INTERIOR &&
        (anchor[j] != 0.0 || x[j] != 0.0);
    if (released) mask[j] = HPRLP_XBAR_INTERIOR;
    const unsigned votes = __ballot_sync(0xffffffffu, released);
    if ((threadIdx.x & 31) == 0 && votes) atomicAdd(changed_count, __popc(votes));
}

__global__ void initialize_x_bar_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *x_bar,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int *changed,
    int *free_count_by_warp,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    int free_count = 0;
    if (index < n) {
        const std::uint8_t old_mask = mask[index];
        const HPRLP_FLOAT value = x_bar[index];
        const std::uint8_t new_mask =
            value == lower[index] ? HPRLP_XBAR_AT_LOWER :
            (value == upper[index] ? HPRLP_XBAR_AT_UPPER :
                                     HPRLP_XBAR_INTERIOR);
        mask[index] = new_mask;
        if (new_mask != old_mask) atomicExch(changed, 1);
        free_count = new_mask == HPRLP_XBAR_INTERIOR ? 1 : 0;
    }
    constexpr unsigned full_mask = 0xffffffffu;
    free_count += __shfl_down_sync(full_mask, free_count, 16);
    free_count += __shfl_down_sync(full_mask, free_count, 8);
    free_count += __shfl_down_sync(full_mask, free_count, 4);
    free_count += __shfl_down_sync(full_mask, free_count, 2);
    free_count += __shfl_down_sync(full_mask, free_count, 1);
    const int lane = threadIdx.x & 31;
    if (lane == 0 && index < n) {
        const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        free_count_by_warp[warp] = free_count;
    }
}

__global__ void count_current_interior_by_warp_kernel(
    const HPRLP_FLOAT *x_bar,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int *free_count_by_warp,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const bool interior = index < n &&
        x_bar[index] != lower[index] && x_bar[index] != upper[index];
    const unsigned selected = __ballot_sync(0xffffffffu, interior);
    if ((threadIdx.x & 31) == 0 && index < n) {
        free_count_by_warp[index >> 5] = __popc(selected);
    }
}

__global__ void update_x_bar_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *x_bar,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int *changed,
    int *changed_count,
    int *free_count_by_warp,
    int *delta_count,
    int *delta_indices,
    std::uint8_t *delta_old_mask,
    bool record_delta,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    int free_count = 0;
    if (index < n) {
        const std::uint8_t old_mask = mask[index];
        std::uint8_t new_mask = old_mask;
        if (old_mask != HPRLP_XBAR_INTERIOR) {
            const HPRLP_FLOAT value = x_bar[index];
            new_mask =
                value == lower[index] ? HPRLP_XBAR_AT_LOWER :
                (value == upper[index] ? HPRLP_XBAR_AT_UPPER :
                                         HPRLP_XBAR_INTERIOR);
            mask[index] = new_mask;
            if (new_mask != old_mask) {
                atomicExch(changed, 1);
                if (record_delta) {
                    atomicAdd(changed_count, 1);
                    if (new_mask == HPRLP_XBAR_INTERIOR) {
                        const int slot = atomicAdd(delta_count, 1);
                        delta_indices[slot] = index;
                        delta_old_mask[slot] = old_mask;
                    }
                }
            }
        }
        free_count = new_mask == HPRLP_XBAR_INTERIOR ? 1 : 0;
    }
    constexpr unsigned full_mask = 0xffffffffu;
    free_count += __shfl_down_sync(full_mask, free_count, 16);
    free_count += __shfl_down_sync(full_mask, free_count, 8);
    free_count += __shfl_down_sync(full_mask, free_count, 4);
    free_count += __shfl_down_sync(full_mask, free_count, 2);
    free_count += __shfl_down_sync(full_mask, free_count, 1);
    const int lane = threadIdx.x & 31;
    if (lane == 0 && index < n) {
        const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        free_count_by_warp[warp] = free_count;
    }
}

__global__ void release_x_bar_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *x_bar,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n || mask[index] == HPRLP_XBAR_INTERIOR) return;
    const HPRLP_FLOAT value = x_bar[index];
    if (value != lower[index] && value != upper[index]) {
        mask[index] = HPRLP_XBAR_INTERIOR;
    }
}
