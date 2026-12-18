// Included only by src/solver/sieving/col_sieving.cu; never compile separately.
// Legacy row-engine kernels; not the Note row_sieving.cu engine.

__global__ void initialize_y_bar_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *y_bar,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    int *changed,
    int *active_count_by_warp,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = false;
    if (row < m) {
        const bool freezable = bound_type[row] != 0 &&
            lower[row] != upper[row];
        active = !freezable || y_bar[row] != 0.0;
        const std::uint8_t new_mask = active ? 1 : 0;
        if (mask[row] != new_mask) atomicExch(changed, 1);
        mask[row] = new_mask;
    }
    const unsigned selected = __ballot_sync(0xffffffffu, active);
    if ((threadIdx.x & 31) == 0 && row < m) {
        active_count_by_warp[row >> 5] = __popc(selected);
    }
}

__global__ void count_current_active_rows_by_warp_kernel(
    const HPRLP_FLOAT *y_bar,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    int *active_count_by_warp,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = false;
    if (row < m) {
        const bool freezable = bound_type[row] != 0 &&
            lower[row] != upper[row];
        active = !freezable || y_bar[row] != 0.0;
    }
    const unsigned selected = __ballot_sync(0xffffffffu, active);
    if ((threadIdx.x & 31) == 0 && row < m) {
        active_count_by_warp[row >> 5] = __popc(selected);
    }
}

__global__ void update_y_bar_mask_kernel(
    std::uint8_t *mask,
    const HPRLP_FLOAT *y_bar,
    int *changed,
    int *active_count_by_warp,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = false;
    if (row < m) {
        active = mask[row] != 0;
        if (!active && y_bar[row] != 0.0) {
            mask[row] = 1;
            active = true;
            atomicExch(changed, 1);
        }
    }
    const unsigned selected = __ballot_sync(0xffffffffu, active);
    if ((threadIdx.x & 31) == 0 && row < m) {
        active_count_by_warp[row >> 5] = __popc(selected);
    }
}

__global__ void scatter_active_row_indices_kernel(
    const std::uint8_t *mask,
    const int *offsets_by_warp,
    int *selected_indices,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = row < m && mask[row] != 0;
    const unsigned selected = __ballot_sync(0xffffffffu, active);
    if (!active) return;
    const int lane = threadIdx.x & 31;
    const unsigned lanes_before = lane == 0 ? 0u : ((1u << lane) - 1u);
    selected_indices[offsets_by_warp[row >> 5] +
                     __popc(selected & lanes_before)] = row;
}

__global__ void count_delta_rows_by_warp_kernel(
    const std::uint8_t *mask,
    const std::uint8_t *base_mask,
    int *counts_by_warp,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = row < m && mask[row] != 0 &&
        base_mask[row] == 0;
    const unsigned ballot = __ballot_sync(0xffffffffu, selected);
    if ((threadIdx.x & 31) == 0 && row < m) {
        counts_by_warp[row >> 5] = __popc(ballot);
    }
}

__global__ void scatter_delta_row_indices_kernel(
    const std::uint8_t *mask,
    const std::uint8_t *base_mask,
    const int *offsets_by_warp,
    int *selected_indices,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const bool selected = row < m && mask[row] != 0 &&
        base_mask[row] == 0;
    const unsigned ballot = __ballot_sync(0xffffffffu, selected);
    if (!selected) return;
    const int lane = threadIdx.x & 31;
    const unsigned lanes_before = lane == 0 ? 0u : ((1u << lane) - 1u);
    selected_indices[offsets_by_warp[row >> 5] +
                     __popc(ballot & lanes_before)] = row;
}

__global__ void remap_sieved_row_columns_kernel(
    int *columns,
    const int *active_to_original,
    int nnz) {
    const int entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < nnz) columns[entry] = active_to_original[columns[entry]];
}

__global__ void zero_inactive_y_state_kernel(
    HPRLP_FLOAT *y,
    HPRLP_FLOAT *last_y,
    const std::uint8_t *mask,
    int m) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && mask[row] == 0) {
        y[row] = 0.0;
        last_y[row] = 0.0;
    }
}

__global__ void gather_sieved_row_state_kernel(
    HPRLP_FLOAT *sieved_y,
    HPRLP_FLOAT *sieved_last_y,
    HPRLP_FLOAT *sieved_lower,
    HPRLP_FLOAT *sieved_upper,
    const HPRLP_FLOAT *y,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const int *active_to_original,
    int active_count) {
    const int sieved_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_row >= active_count) return;
    const int row = active_to_original[sieved_row];
    sieved_y[sieved_row] = y[row];
    sieved_last_y[sieved_row] = last_y[row];
    sieved_lower[sieved_row] = lower[row];
    sieved_upper[sieved_row] = upper[row];
}

__global__ void scatter_sieved_row_state_kernel(
    HPRLP_FLOAT *y,
    HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *sieved_y,
    const HPRLP_FLOAT *sieved_last_y,
    const int *active_to_original,
    int active_count) {
    const int sieved_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_row >= active_count) return;
    const int row = active_to_original[sieved_row];
    y[row] = sieved_y[sieved_row];
    last_y[row] = sieved_last_y[sieved_row];
}

__global__ void update_sieved_row_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *sieved_ax,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int active_count) {
    const int sieved_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_row >= active_count) return;
    const HPRLP_FLOAT current = y[sieved_row];
    const HPRLP_FLOAT value = sieved_ax[sieved_row] -
        sigma_params[1] * current;
    const HPRLP_FLOAT delta = fmax(
        lower[sieved_row] - value,
        fmin(upper[sieved_row] - value, 0.0));
    const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
    y[sieved_row] = halpern_factors[1] * (2.0 * y_bar - current) +
        halpern_factors[0] * last_y[sieved_row];
}

__global__ void update_sieved_row_y_full_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *sieved_ax,
    const HPRLP_FLOAT *last_y,
    const int *active_to_original,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int active_count) {
    const int sieved_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_row >= active_count) return;
    const int row = active_to_original[sieved_row];
    const HPRLP_FLOAT current = y[row];
    const HPRLP_FLOAT value = sieved_ax[sieved_row] -
        sigma_params[1] * current;
    const HPRLP_FLOAT delta = fmax(
        lower[row] - value, fmin(upper[row] - value, 0.0));
    const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
    y[row] = halpern_factors[1] * (2.0 * y_bar - current) +
        halpern_factors[0] * last_y[row];
}

__global__ void update_sieved_row_x_with_delta_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *base_aty,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *y,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int n) {
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= n) return;
    HPRLP_FLOAT correction = 0.0;
    for (int entry = delta_row_ptr[column];
         entry < delta_row_ptr[column + 1]; ++entry) {
        correction = fma(
            delta_values[entry], y[delta_columns[entry]], correction);
    }
    const HPRLP_FLOAT current = x[column];
    const HPRLP_FLOAT projected = fmin(
        upper[column], fmax(
            lower[column], current + sigma_params[0] *
                (base_aty[column] + correction - objective[column])));
    const HPRLP_FLOAT reflected = 2.0 * projected - current;
    x[column] = fma(
        halpern_factors[1], reflected,
        halpern_factors[0] * last_x[column]);
    x_hat[column] = reflected;
}

__global__ void fused_sieved_row_x_short_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *base_y,
    const int *base_row_ptr,
    const int *base_columns,
    const HPRLP_FLOAT *base_values,
    const HPRLP_FLOAT *delta_y,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= row_count) return;
    const int row = row_ids[item];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = base_row_ptr[row];
         entry < base_row_ptr[row + 1]; ++entry) {
        sum = fma(base_values[entry], base_y[base_columns[entry]], sum);
    }
    if (delta_row_ptr != nullptr) {
        for (int entry = delta_row_ptr[row];
             entry < delta_row_ptr[row + 1]; ++entry) {
            sum = fma(
                delta_values[entry], delta_y[delta_columns[entry]], sum);
        }
    }
    const HPRLP_FLOAT current = x[row];
    const HPRLP_FLOAT projected = project_x_with_bounds(
        fma(sigma_params[0], sum - objective[row], current),
        lower[row], upper[row], bound_type[row]);
    const HPRLP_FLOAT reflected = 2.0 * projected - current;
    x[row] = fma(
        halpern_factors[1], reflected,
        halpern_factors[0] * last_x[row]);
    x_hat[row] = reflected;
}

__global__ void fused_sieved_row_x_warp_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *base_y,
    const int *base_row_ptr,
    const int *base_columns,
    const HPRLP_FLOAT *base_values,
    const HPRLP_FLOAT *delta_y,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= row_count) return;
    const int row = row_ids[warp];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = base_row_ptr[row] + lane;
         entry < base_row_ptr[row + 1]; entry += 32) {
        sum = fma(base_values[entry], base_y[base_columns[entry]], sum);
    }
    if (delta_row_ptr != nullptr) {
        for (int entry = delta_row_ptr[row] + lane;
             entry < delta_row_ptr[row + 1]; entry += 32) {
            sum = fma(
                delta_values[entry], delta_y[delta_columns[entry]], sum);
        }
    }
    constexpr unsigned mask = 0xffffffffu;
    sum += __shfl_down_sync(mask, sum, 16);
    sum += __shfl_down_sync(mask, sum, 8);
    sum += __shfl_down_sync(mask, sum, 4);
    sum += __shfl_down_sync(mask, sum, 2);
    sum += __shfl_down_sync(mask, sum, 1);
    if (lane != 0) return;
    const HPRLP_FLOAT current = x[row];
    const HPRLP_FLOAT projected = project_x_with_bounds(
        fma(sigma_params[0], sum - objective[row], current),
        lower[row], upper[row], bound_type[row]);
    const HPRLP_FLOAT reflected = 2.0 * projected - current;
    x[row] = fma(
        halpern_factors[1], reflected,
        halpern_factors[0] * last_x[row]);
    x_hat[row] = reflected;
}

__device__ __forceinline__ HPRLP_FLOAT sieved_row_y_update(
    HPRLP_FLOAT current,
    HPRLP_FLOAT activity,
    HPRLP_FLOAT lower,
    HPRLP_FLOAT upper,
    HPRLP_FLOAT last,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const HPRLP_FLOAT value = fma(-sigma_params[1], current, activity);
    const HPRLP_FLOAT delta = fmax(
        lower - value, fmin(upper - value, 0.0));
    const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
    return fma(
        halpern_factors[1], 2.0 * y_bar - current,
        halpern_factors[0] * last);
}

__global__ void fused_sieved_row_y_short_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *x_hat,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const int *active_to_original,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= row_count) return;
    const int sieved_row = row_ids[item];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[sieved_row];
         entry < row_ptr[sieved_row + 1]; ++entry) {
        sum = fma(values[entry], x_hat[columns[entry]], sum);
    }
    const int state_row = active_to_original != nullptr
        ? active_to_original[sieved_row] : sieved_row;
    y[state_row] = sieved_row_y_update(
        y[state_row], sum, lower[state_row], upper[state_row],
        last_y[state_row], sigma_params, halpern_factors);
}

__global__ void fused_sieved_row_y_warp_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *x_hat,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const int *active_to_original,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= row_count) return;
    const int sieved_row = row_ids[warp];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[sieved_row] + lane;
         entry < row_ptr[sieved_row + 1]; entry += 32) {
        sum = fma(values[entry], x_hat[columns[entry]], sum);
    }
    constexpr unsigned mask = 0xffffffffu;
    sum += __shfl_down_sync(mask, sum, 16);
    sum += __shfl_down_sync(mask, sum, 8);
    sum += __shfl_down_sync(mask, sum, 4);
    sum += __shfl_down_sync(mask, sum, 2);
    sum += __shfl_down_sync(mask, sum, 1);
    if (lane != 0) return;
    const int state_row = active_to_original != nullptr
        ? active_to_original[sieved_row] : sieved_row;
    y[state_row] = sieved_row_y_update(
        y[state_row], sum, lower[state_row], upper[state_row],
        last_y[state_row], sigma_params, halpern_factors);
}

__global__ void update_sieved_row_delta_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *x_hat,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int delta_count) {
    const int delta_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (delta_row >= delta_count) return;
    HPRLP_FLOAT activity = 0.0;
    for (int entry = row_ptr[delta_row];
         entry < row_ptr[delta_row + 1]; ++entry) {
        activity = fma(values[entry], x_hat[columns[entry]], activity);
    }
    const HPRLP_FLOAT current = y[delta_row];
    const HPRLP_FLOAT value = activity - sigma_params[1] * current;
    const HPRLP_FLOAT delta = fmax(
        lower[delta_row] - value,
        fmin(upper[delta_row] - value, 0.0));
    const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
    y[delta_row] = fma(
        halpern_factors[1], 2.0 * y_bar - current,
        halpern_factors[0] * last_y[delta_row]);
}

__global__ void update_sieved_row_delta_y_full_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *x_hat,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const int *delta_to_original,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int delta_count) {
    const int delta_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (delta_row >= delta_count) return;
    HPRLP_FLOAT activity = 0.0;
    for (int entry = row_ptr[delta_row];
         entry < row_ptr[delta_row + 1]; ++entry) {
        activity = fma(values[entry], x_hat[columns[entry]], activity);
    }
    const int row = delta_to_original[delta_row];
    const HPRLP_FLOAT current = y[row];
    const HPRLP_FLOAT value = activity - sigma_params[1] * current;
    const HPRLP_FLOAT delta = fmax(
        lower[row] - value, fmin(upper[row] - value, 0.0));
    const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
    y[row] = fma(
        halpern_factors[1], 2.0 * y_bar - current,
        halpern_factors[0] * last_y[row]);
}
