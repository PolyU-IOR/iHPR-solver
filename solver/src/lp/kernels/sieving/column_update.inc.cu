// Included only by src/solver/sieving/col_sieving.cu; never compile separately.
// Column X/Y updates, delta work and deferred empty-row updates.

__global__ void update_sieved_x_from_aty_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *aty,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const HPRLP_FLOAT current = x[index];
    const HPRLP_FLOAT projected = project_x_with_bounds(
        current + sigma_params[0] * (aty[index] - objective[index]),
        lower[index], upper[index], bound_type[index]);
    const HPRLP_FLOAT reflected = 2.0 * projected - current;
    x[index] = fma(halpern_factors[1], reflected,
                   halpern_factors[0] * last_x[index]);
    x_hat[index] = reflected;
}


__global__ void fused_sieved_x_short_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *y,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= row_count) return;
    const int row = row_ids[item];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry) {
        sum = fma(values[entry], y[columns[entry]], sum);
    }
    const HPRLP_FLOAT current = x[row];
    const HPRLP_FLOAT projected = project_x_with_bounds(
        fma(sigma_params[0], sum - objective[row], current),
        lower[row], upper[row], bound_type[row]);
    const HPRLP_FLOAT reflected = 2.0 * projected - current;
    x[row] = fma(halpern_factors[1], reflected,
                 halpern_factors[0] * last_x[row]);
    x_hat[row] = reflected;
}

__global__ void fused_sieved_x_warp_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *y,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= row_count) return;
    const int row = row_ids[warp];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[row] + lane;
         entry < row_ptr[row + 1]; entry += 32) {
        sum = fma(values[entry], y[columns[entry]], sum);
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
    x[row] = fma(halpern_factors[1], reflected,
                 halpern_factors[0] * last_x[row]);
    x_hat[row] = reflected;
}

__global__ void fused_sieved_delta_x_short_with_input_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    HPRLP_FLOAT *delta_input,
    const HPRLP_FLOAT *delta_fixed,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *y,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= row_count) return;
    const int row = row_ids[item];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry) {
        sum = fma(values[entry], y[columns[entry]], sum);
    }
    const HPRLP_FLOAT current = x[row];
    const HPRLP_FLOAT projected = project_x_with_bounds(
        fma(sigma_params[0], sum - objective[row], current),
        lower[row], upper[row], bound_type[row]);
    const HPRLP_FLOAT reflected = 2.0 * projected - current;
    x[row] = fma(halpern_factors[1], reflected,
                 halpern_factors[0] * last_x[row]);
    x_hat[row] = reflected;
    delta_input[row] = reflected - delta_fixed[row];
}

__global__ void fused_sieved_delta_x_warp_with_input_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_hat,
    HPRLP_FLOAT *delta_input,
    const HPRLP_FLOAT *delta_fixed,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *objective,
    const HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *y,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= row_count) return;
    const int row = row_ids[warp];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[row] + lane;
         entry < row_ptr[row + 1]; entry += 32) {
        sum = fma(values[entry], y[columns[entry]], sum);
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
    x[row] = fma(halpern_factors[1], reflected,
                 halpern_factors[0] * last_x[row]);
    x_hat[row] = reflected;
    delta_input[row] = reflected - delta_fixed[row];
}

__device__ __forceinline__ HPRLP_FLOAT sieved_y_update(
    HPRLP_FLOAT current,
    HPRLP_FLOAT activity,
    HPRLP_FLOAT lower,
    HPRLP_FLOAT upper,
    std::uint8_t bound_type,
    HPRLP_FLOAT last,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const HPRLP_FLOAT value = fma(-sigma_params[1], current, activity);
    const HPRLP_FLOAT delta =
        project_y_delta(value, lower, upper, bound_type);
    const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
    return fma(halpern_factors[1], 2.0 * y_bar - current,
               halpern_factors[0] * last);
}

__global__ void update_sieved_full_order_y_from_sieved_ax_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *sieved_ax,
    const int *original_to_nonempty,
    const HPRLP_FLOAT *fixed_shift,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *delta_input,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_fixed,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const HPRLP_FLOAT *delta_ax,
    const std::uint32_t *delta_nonempty_words,
    bool use_delta,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;
    const int sieved_position = original_to_nonempty[row];
    const bool delta_nonempty = use_delta &&
        (delta_nonempty_words[row >> 5] & (1u << (row & 31))) != 0;
    HPRLP_FLOAT activity = fixed_shift[row];
    if (sieved_position >= 0) activity += sieved_ax[sieved_position];
    if (delta_ax != nullptr && delta_nonempty) {
        activity += delta_ax[row];
    } else if (delta_nonempty) {
        for (int entry = delta_row_ptr[row];
             entry < delta_row_ptr[row + 1]; ++entry) {
            const int column = delta_columns[entry];
            const HPRLP_FLOAT input = delta_input != nullptr
                ? delta_input[column]
                : delta_x_hat[column] - delta_fixed[column];
            activity = fma(
                delta_values[entry], input, activity);
        }
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    if (scaled_y != nullptr) {
        scaled_y[row] = updated * inverse_row_norm[row];
    }
}

__global__ void update_sieved_nonempty_y_from_sieved_ax_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *sieved_ax,
    const int *nonempty_to_original,
    const HPRLP_FLOAT *fixed_shift,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *delta_input,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_fixed,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const HPRLP_FLOAT *delta_ax,
    const std::uint32_t *delta_nonempty_words,
    bool use_delta,
    int nonempty_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const int sieved_position = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_position >= nonempty_count) return;
    const int row = nonempty_to_original[sieved_position];
    const bool delta_nonempty = use_delta &&
        (delta_nonempty_words[row >> 5] & (1u << (row & 31))) != 0;
    HPRLP_FLOAT activity =
        fixed_shift[row] + sieved_ax[sieved_position];
    if (delta_ax != nullptr && delta_nonempty) {
        activity += delta_ax[row];
    } else if (delta_nonempty) {
        for (int entry = delta_row_ptr[row];
             entry < delta_row_ptr[row + 1]; ++entry) {
            const int column = delta_columns[entry];
            const HPRLP_FLOAT input = delta_input != nullptr
                ? delta_input[column]
                : delta_x_hat[column] - delta_fixed[column];
            activity = fma(delta_values[entry], input, activity);
        }
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    if (scaled_y != nullptr) {
        scaled_y[row] = updated * inverse_row_norm[row];
    }
}

__global__ void update_sieved_delta_only_y_for_nonempty_cusparse_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *fixed_shift,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *delta_input,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_fixed,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const HPRLP_FLOAT *delta_ax,
    const int *row_ids,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= row_count) return;
    const int row = row_ids[position];
    HPRLP_FLOAT activity = fixed_shift[row];
    if (delta_ax != nullptr) {
        activity += delta_ax[row];
    } else {
        for (int entry = delta_row_ptr[row];
             entry < delta_row_ptr[row + 1]; ++entry) {
            const int column = delta_columns[entry];
            const HPRLP_FLOAT input = delta_input != nullptr
                ? delta_input[column]
                : delta_x_hat[column] - delta_fixed[column];
            activity = fma(delta_values[entry], input, activity);
        }
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    if (scaled_y != nullptr) {
        scaled_y[row] = updated * inverse_row_norm[row];
    }
}

__device__ __forceinline__ HPRLP_FLOAT sieved_signed_delta_input(
    std::uint32_t entry,
    const HPRLP_FLOAT *delta_scaled_x_hat,
    const HPRLP_FLOAT *delta_scaled_fixed) {
    const int column = static_cast<int>(entry & 0x7fffffffu);
    const HPRLP_FLOAT value =
        delta_scaled_x_hat[column] - delta_scaled_fixed[column];
    return (entry & 0x80000000u) != 0 ? -value : value;
}

__global__ void update_sieved_signed_delta_only_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *fixed_shift,
    const HPRLP_FLOAT *delta_scaled_x_hat,
    const HPRLP_FLOAT *delta_scaled_fixed,
    const int *delta_row_ptr,
    const std::uint32_t *delta_entries,
    const int *row_ids,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= row_count) return;
    const int row = row_ids[position];
    HPRLP_FLOAT delta_sum = 0.0;
    for (int entry = delta_row_ptr[row];
         entry < delta_row_ptr[row + 1]; ++entry) {
        delta_sum += sieved_signed_delta_input(
            delta_entries[entry], delta_scaled_x_hat, delta_scaled_fixed);
    }
    HPRLP_FLOAT activity = fixed_shift[row];
    activity += delta_sum * inverse_row_norm[row];
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    scaled_y[row] = updated * inverse_row_norm[row];
}

__global__ void update_sieved_dictionary_delta_only_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *fixed_shift,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    const int *row_ids,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors) {
    const int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= row_count) return;
    const int row = row_ids[position];
    HPRLP_FLOAT activity = fixed_shift[row];
    for (int entry = delta_row_ptr[row];
         entry < delta_row_ptr[row + 1]; ++entry) {
        const int column = delta_columns[entry];
        const HPRLP_FLOAT fixed =
            delta_old_mask[column] == HPRLP_XBAR_AT_LOWER
                ? delta_lower[column]
                : (delta_old_mask[column] == HPRLP_XBAR_AT_UPPER
                       ? delta_upper[column]
                       : 0.0);
        activity = fma(
            delta_values[entry], delta_x_hat[column] - fixed, activity);
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    if (scaled_y != nullptr) {
        scaled_y[row] = updated * inverse_row_norm[row];
    }
}

template <int BatchSize>
__global__ void update_sieved_signed_empty_y_batch_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *fixed_shift,
    const std::uint32_t *delta_nonempty_words,
    const int *row_ids,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factor_batch) {
    const int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= row_count) return;
    const int row = row_ids[position];
    if (delta_nonempty_words != nullptr &&
        (delta_nonempty_words[row >> 5] & (1u << (row & 31))) != 0) {
        return;
    }
    HPRLP_FLOAT current = y[row];
    const HPRLP_FLOAT activity = fixed_shift[row];
    const HPRLP_FLOAT row_lower = lower[row];
    const HPRLP_FLOAT row_upper = upper[row];
    const std::uint8_t row_bound_type = bound_type[row];
    const HPRLP_FLOAT anchor = last_y[row];
    #pragma unroll
    for (int iteration = 0; iteration < BatchSize; ++iteration) {
        current = sieved_y_update(
            current, activity, row_lower, row_upper, row_bound_type, anchor,
            sigma_params, halpern_factor_batch + 2 * iteration);
    }
    y[row] = current;
    scaled_y[row] = current * inverse_row_norm[row];
}

template <int BatchSize>
__global__ void update_sieved_dictionary_empty_y_batch_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *fixed_shift,
    const int *base_row_ptr,
    const std::uint32_t *delta_nonempty_words,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factor_batch) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count || base_row_ptr[row] != base_row_ptr[row + 1]) {
        return;
    }
    if (delta_nonempty_words != nullptr &&
        (delta_nonempty_words[row >> 5] & (1u << (row & 31))) != 0) {
        return;
    }
    HPRLP_FLOAT current = y[row];
    const HPRLP_FLOAT activity = fixed_shift[row];
    const HPRLP_FLOAT row_lower = lower[row];
    const HPRLP_FLOAT row_upper = upper[row];
    const std::uint8_t row_bound_type = bound_type[row];
    const HPRLP_FLOAT anchor = last_y[row];
    #pragma unroll
    for (int iteration = 0; iteration < BatchSize; ++iteration) {
        current = sieved_y_update(
            current, activity, row_lower, row_upper, row_bound_type, anchor,
            sigma_params, halpern_factor_batch + 2 * iteration);
    }
    y[row] = current;
    if (scaled_y != nullptr) {
        scaled_y[row] = current * inverse_row_norm[row];
    }
}

__global__ void update_sieved_deferred_empty_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *fixed_shift,
    const std::uint32_t *delta_nonempty_words,
    const int *row_ids,
    int row_count,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *deferred_halpern_factors,
    int deferred_iterations) {
    const int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= row_count || deferred_iterations <= 0) return;
    const int row = row_ids[position];
    if (delta_nonempty_words != nullptr &&
        (delta_nonempty_words[row >> 5] & (1u << (row & 31))) != 0) {
        return;
    }

    HPRLP_FLOAT current = y[row];
    const HPRLP_FLOAT activity = fixed_shift[row];
    const HPRLP_FLOAT row_lower = lower[row];
    const HPRLP_FLOAT row_upper = upper[row];
    const std::uint8_t row_bound_type = bound_type[row];
    const HPRLP_FLOAT anchor = last_y[row];
    for (int offset = 0; offset < deferred_iterations; ++offset) {
        const HPRLP_FLOAT value =
            fma(-sigma_params[1], current, activity);
        const HPRLP_FLOAT delta = project_y_delta(
            value, row_lower, row_upper, row_bound_type);
        const HPRLP_FLOAT y_bar = sigma_params[2] * delta;
        const HPRLP_FLOAT factor1 =
            deferred_halpern_factors[2 * offset];
        current = fma(
            deferred_halpern_factors[2 * offset + 1],
            2.0 * y_bar - current, factor1 * anchor);
    }
    y[row] = current;
    if (scaled_y != nullptr) {
        scaled_y[row] = current * inverse_row_norm[row];
    }
}

__global__ void prepare_sieved_deferred_halpern_factors_kernel(
    const int *halpern_inner_after,
    HPRLP_FLOAT *deferred_halpern_factors,
    int deferred_iterations) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const int first_inner = halpern_inner_after[0] - deferred_iterations;
    for (int offset = 0; offset < deferred_iterations; ++offset) {
        const HPRLP_FLOAT factor1 =
            1.0 / (static_cast<HPRLP_FLOAT>(first_inner + offset) + 2.0);
        deferred_halpern_factors[2 * offset] = factor1;
        deferred_halpern_factors[2 * offset + 1] = 1.0 - factor1;
    }
}

__device__ __forceinline__ HPRLP_FLOAT sieved_fixed_value(
    std::uint8_t old_mask, HPRLP_FLOAT lower, HPRLP_FLOAT upper) {
    return old_mask == HPRLP_XBAR_AT_LOWER ? lower :
        (old_mask == HPRLP_XBAR_AT_UPPER ? upper : 0.0);
}

__device__ __forceinline__ HPRLP_FLOAT add_sieved_delta_activity(
    int row, HPRLP_FLOAT activity,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values) {
    for (int entry = delta_row_ptr[row];
         entry < delta_row_ptr[row + 1]; ++entry) {
        const int column = delta_columns[entry];
        const HPRLP_FLOAT fixed = sieved_fixed_value(
            delta_old_mask[column], delta_lower[column],
            delta_upper[column]);
        activity = fma(delta_values[entry],
                       delta_x_hat[column] - fixed, activity);
    }
    return activity;
}

__global__ void sieved_unit_factorized_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *scaled_x_hat,
    const HPRLP_FLOAT *inverse_row_norm,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *fixed_shift,
    const int *row_ptr,
    const int *column_indices,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    bool use_delta,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int uniform_unit_sign,
    int row_count) {
    const int row = blockIdx.x;
    if (row >= row_count) return;

    constexpr int kWarpSize = 32;
    constexpr int kMaxWarpsPerBlock = 32;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    const int warps_per_block = blockDim.x / kWarpSize;
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[row] + threadIdx.x;
         entry < row_ptr[row + 1]; entry += blockDim.x) {
        sum += scaled_x_hat[column_indices[entry]];
    }
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    __shared__ HPRLP_FLOAT warp_sums[kMaxWarpsPerBlock];
    if (lane == 0) warp_sums[warp] = sum;
    __syncthreads();
    if (warp != 0) return;

    sum = lane < warps_per_block ? warp_sums[lane] : 0.0;
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane != 0) return;

    HPRLP_FLOAT activity = sum * inverse_row_norm[row];
    if (uniform_unit_sign < 0) activity = -activity;
    activity += fixed_shift[row];
    if (use_delta) {
        activity = add_sieved_delta_activity(
            row, activity, delta_x_hat, delta_lower, delta_upper,
            delta_old_mask, delta_row_ptr, delta_columns, delta_values);
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    scaled_y[row] = updated * inverse_row_norm[row];
}

__global__ void sieved_unit_active_scatter_y_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *scattered_activity,
    const HPRLP_FLOAT *inverse_row_norm,
    HPRLP_FLOAT *scaled_y,
    const HPRLP_FLOAT *fixed_shift,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    bool use_delta,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int uniform_unit_sign,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;

    HPRLP_FLOAT activity =
        scattered_activity[row] * inverse_row_norm[row];
    if (uniform_unit_sign < 0) activity = -activity;
    activity += fixed_shift[row];
    if (use_delta) {
        activity = add_sieved_delta_activity(
            row, activity, delta_x_hat, delta_lower, delta_upper,
            delta_old_mask, delta_row_ptr, delta_columns, delta_values);
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    scaled_y[row] = updated * inverse_row_norm[row];
}

__global__ void update_sieved_y_delta_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *base_activity,
    const HPRLP_FLOAT *fixed_shift,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    HPRLP_FLOAT *scaled_y_output,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;
    HPRLP_FLOAT activity = base_activity[row] + fixed_shift[row];
    for (int entry = delta_row_ptr[row];
         entry < delta_row_ptr[row + 1]; ++entry) {
        const int column = delta_columns[entry];
        const HPRLP_FLOAT fixed = sieved_fixed_value(
            delta_old_mask[column], delta_lower[column],
            delta_upper[column]);
        activity = fma(delta_values[entry],
                       delta_x_hat[column] - fixed, activity);
    }
    const HPRLP_FLOAT updated = sieved_y_update(
        y[row], activity, lower[row], upper[row], bound_type[row],
        last_y[row], sigma_params, halpern_factors);
    y[row] = updated;
    if (scaled_y_output != nullptr) {
        scaled_y_output[row] = updated * inverse_row_norm[row];
    }
}

__global__ void fused_sieved_y_short_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *x_hat,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *fixed_shift,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    bool use_delta,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int item = blockIdx.x * blockDim.x + threadIdx.x;
    if (item >= row_count) return;
    const int row = row_ids[item];
    HPRLP_FLOAT sum = fixed_shift[row];
    for (int entry = row_ptr[row]; entry < row_ptr[row + 1]; ++entry) {
        sum = fma(values[entry], x_hat[columns[entry]], sum);
    }
    if (use_delta) {
        for (int entry = delta_row_ptr[row];
             entry < delta_row_ptr[row + 1]; ++entry) {
            const int column = delta_columns[entry];
            const HPRLP_FLOAT fixed = sieved_fixed_value(
                delta_old_mask[column], delta_lower[column],
                delta_upper[column]);
            sum = fma(delta_values[entry],
                      delta_x_hat[column] - fixed, sum);
        }
    }
    y[row] = sieved_y_update(y[row], sum, lower[row], upper[row],
                              bound_type[row], last_y[row], sigma_params,
                              halpern_factors);
}

__global__ void fused_sieved_y_warp_kernel(
    HPRLP_FLOAT *y,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *bound_type,
    const HPRLP_FLOAT *last_y,
    const HPRLP_FLOAT *x_hat,
    const int *row_ptr,
    const int *columns,
    const HPRLP_FLOAT *values,
    const HPRLP_FLOAT *fixed_shift,
    const HPRLP_FLOAT *delta_x_hat,
    const HPRLP_FLOAT *delta_lower,
    const HPRLP_FLOAT *delta_upper,
    const std::uint8_t *delta_old_mask,
    const int *delta_row_ptr,
    const int *delta_columns,
    const HPRLP_FLOAT *delta_values,
    bool use_delta,
    const HPRLP_FLOAT *sigma_params,
    const HPRLP_FLOAT *halpern_factors,
    const int *row_ids,
    int row_count) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp >= row_count) return;
    const int row = row_ids[warp];
    HPRLP_FLOAT sum = 0.0;
    for (int entry = row_ptr[row] + lane;
         entry < row_ptr[row + 1]; entry += 32) {
        sum = fma(values[entry], x_hat[columns[entry]], sum);
    }
    if (use_delta) {
        for (int entry = delta_row_ptr[row] + lane;
             entry < delta_row_ptr[row + 1]; entry += 32) {
            const int column = delta_columns[entry];
            const HPRLP_FLOAT fixed = sieved_fixed_value(
                delta_old_mask[column], delta_lower[column],
                delta_upper[column]);
            sum = fma(delta_values[entry],
                      delta_x_hat[column] - fixed, sum);
        }
    }
    constexpr unsigned mask = 0xffffffffu;
    sum += __shfl_down_sync(mask, sum, 16);
    sum += __shfl_down_sync(mask, sum, 8);
    sum += __shfl_down_sync(mask, sum, 4);
    sum += __shfl_down_sync(mask, sum, 2);
    sum += __shfl_down_sync(mask, sum, 1);
    if (lane != 0) return;
    sum += fixed_shift[row];
    y[row] = sieved_y_update(y[row], sum, lower[row], upper[row],
                              bound_type[row], last_y[row], sigma_params,
                              halpern_factors);
}
