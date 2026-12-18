// Included only by src/solver/sieving/col_sieving.cu; never compile separately.
// Selected CSR, index encodings, gathers and fixed contributions.

template <typename SelectedOffset, typename OriginalOffset>
__global__ void selected_csr_row_lengths_kernel(
    SelectedOffset *selected_row_ptr,
    const int *selected_to_original,
    const OriginalOffset *original_row_ptr,
    int selected_count) {
    const int selected_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (selected_row >= selected_count) return;
    const int original_row = selected_to_original[selected_row];
    selected_row_ptr[selected_row + 1] = static_cast<SelectedOffset>(
        original_row_ptr[original_row + 1] -
        original_row_ptr[original_row]);
}

__global__ void narrow_sieved_offsets_kernel(
    int *destination, const std::int64_t *source, int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        destination[index] = static_cast<int>(source[index]);
    }
}

__global__ void build_sieved_row_buckets_kernel(
    const int *row_ptr,
    int *row_buckets,
    int *bucket_counts,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;
    const int row_nnz = row_ptr[row + 1] - row_ptr[row];
    if (row_nnz <= HPRLP_SCALAR_ROW_MAX_NNZ) {
        const int slot = atomicAdd(bucket_counts, 1);
        row_buckets[slot] = row;
    } else {
        const int slot = atomicAdd(bucket_counts + 1, 1);
        row_buckets[row_count - 1 - slot] = row;
    }
}

constexpr int kSievedRowAnalysisFields = 9;
constexpr int kSievedRowShortCount = 0;
constexpr int kSievedRowWarpCount = 1;
constexpr int kSievedRowMaxNnz = 2;
constexpr int kSievedRowFirstDegree = 3;
constexpr int kSievedRowNonuniform = 4;
constexpr int kSievedRowEmptyCount = 5;
constexpr int kSievedRowShortNonemptyCount = 6;
constexpr int kSievedRowMediumCount = 7;
constexpr int kSievedRowLongCount = 8;

__global__ void analyze_sieved_rows_kernel(
    const int *row_ptr,
    int *row_buckets,
    int *analysis,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;
    const int row_nnz = row_ptr[row + 1] - row_ptr[row];
    const int first_degree = row_ptr[1] - row_ptr[0];
    if (row == 0) analysis[kSievedRowFirstDegree] = row_nnz;
    if (row_nnz != first_degree) {
        atomicExch(analysis + kSievedRowNonuniform, 1);
    }
    atomicMax(analysis + kSievedRowMaxNnz, row_nnz);
    if (row_nnz <= HPRLP_SCALAR_ROW_MAX_NNZ) {
        const int slot = atomicAdd(analysis + kSievedRowShortCount, 1);
        row_buckets[slot] = row;
        if (row_nnz == 0) {
            atomicAdd(analysis + kSievedRowEmptyCount, 1);
        } else {
            atomicAdd(analysis + kSievedRowShortNonemptyCount, 1);
        }
    } else {
        const int slot = atomicAdd(analysis + kSievedRowWarpCount, 1);
        row_buckets[row_count - 1 - slot] = row;
        if (row_nnz <= HPRLP_WARP_ROW_MAX_NNZ) {
            atomicAdd(analysis + kSievedRowMediumCount, 1);
        } else {
            atomicAdd(analysis + kSievedRowLongCount, 1);
        }
    }
}

__global__ void collect_sieved_medium_long_rows_kernel(
    const int *row_ptr,
    int *row_buckets,
    int *bucket_counts,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;
    const int row_nnz = row_ptr[row + 1] - row_ptr[row];
    if (row_nnz > HPRLP_SCALAR_ROW_MAX_NNZ &&
        row_nnz <= HPRLP_WARP_ROW_MAX_NNZ) {
        const int slot = atomicAdd(bucket_counts, 1);
        row_buckets[slot] = row;
    } else if (row_nnz > HPRLP_WARP_ROW_MAX_NNZ) {
        const int slot = atomicAdd(bucket_counts + 1, 1);
        row_buckets[row_count - 1 - slot] = row;
    }
}

__global__ void collect_sieved_empty_short_rows_kernel(
    const int *row_ptr,
    int *row_buckets,
    int *bucket_counts,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count) return;
    const int row_nnz = row_ptr[row + 1] - row_ptr[row];
    if (row_nnz > 0 && row_nnz <= HPRLP_SCALAR_ROW_MAX_NNZ) {
        const int slot = atomicAdd(bucket_counts, 1);
        row_buckets[slot] = row;
    } else if (row_nnz == 0) {
        const int slot = atomicAdd(bucket_counts + 1, 1);
        row_buckets[row_count - 1 - slot] = row;
    }
}

__global__ void mark_nonempty_csr_rows_kernel(
    const int *row_ptr,
    std::uint32_t *nonempty_words,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count || row_ptr[row] == row_ptr[row + 1]) return;
    atomicOr(nonempty_words + (row >> 5), 1u << (row & 31));
}

__global__ void build_delta_only_row_list_kernel(
    const int *base_row_ptr,
    const int *delta_row_ptr,
    int *delta_only_rows,
    int *delta_only_count,
    int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_count ||
        base_row_ptr[row] != base_row_ptr[row + 1] ||
        delta_row_ptr[row] == delta_row_ptr[row + 1]) {
        return;
    }
    const int slot = atomicAdd(delta_only_count, 1);
    delta_only_rows[slot] = row;
}

__global__ void count_interior_columns_by_warp_kernel(
    const std::uint8_t *mask,
    int *counts_by_warp,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const bool interior =
        index < n && mask[index] == HPRLP_XBAR_INTERIOR;
    const unsigned selected = __ballot_sync(0xffffffffu, interior);
    if ((threadIdx.x & 31) == 0 && index < n) {
        counts_by_warp[index >> 5] = __popc(selected);
    }
}

__global__ void scatter_interior_column_indices_kernel(
    const std::uint8_t *mask,
    const int *offsets_by_warp,
    int *selected_indices,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const bool interior =
        index < n && mask[index] == HPRLP_XBAR_INTERIOR;
    const unsigned selected = __ballot_sync(0xffffffffu, interior);
    if (!interior) return;
    const int lane = threadIdx.x & 31;
    const unsigned lanes_before = lane == 0 ? 0u : ((1u << lane) - 1u);
    const int rank = __popc(selected & lanes_before);
    selected_indices[offsets_by_warp[index >> 5] + rank] = index;
}

__global__ void gather_sieved_state_kernel(
    HPRLP_FLOAT *x_sieved,
    HPRLP_FLOAT *x_bar_sieved,
    HPRLP_FLOAT *x_hat_sieved,
    HPRLP_FLOAT *last_x_sieved,
    HPRLP_FLOAT *lower_sieved,
    HPRLP_FLOAT *upper_sieved,
    HPRLP_FLOAT *objective_sieved,
    std::uint8_t *bound_type_sieved,
    const HPRLP_FLOAT *x_full,
    const HPRLP_FLOAT *x_bar_full,
    const HPRLP_FLOAT *x_hat_full,
    const HPRLP_FLOAT *last_x_full,
    const HPRLP_FLOAT *lower_full,
    const HPRLP_FLOAT *upper_full,
    const HPRLP_FLOAT *objective_full,
    const std::uint8_t *bound_type_full,
    const int *free_to_original,
    int free_count) {
    const int sieved_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_index >= free_count) return;
    const int original_index = free_to_original[sieved_index];
    x_sieved[sieved_index] = x_full[original_index];
    x_bar_sieved[sieved_index] = x_bar_full[original_index];
    x_hat_sieved[sieved_index] = x_hat_full[original_index];
    last_x_sieved[sieved_index] = last_x_full[original_index];
    lower_sieved[sieved_index] = lower_full[original_index];
    upper_sieved[sieved_index] = upper_full[original_index];
    objective_sieved[sieved_index] = objective_full[original_index];
    bound_type_sieved[sieved_index] = bound_type_full[original_index];
}

__global__ void scatter_sieved_state_kernel(
    HPRLP_FLOAT *x_full,
    HPRLP_FLOAT *x_bar_full,
    HPRLP_FLOAT *x_hat_full,
    const HPRLP_FLOAT *x_sieved,
    const HPRLP_FLOAT *x_bar_sieved,
    const HPRLP_FLOAT *x_hat_sieved,
    const int *free_to_original,
    int free_count) {
    const int sieved_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_index >= free_count) return;
    const int original_index = free_to_original[sieved_index];
    x_full[original_index] = x_sieved[sieved_index];
    x_bar_full[original_index] = x_bar_sieved[sieved_index];
    x_hat_full[original_index] = x_hat_sieved[sieved_index];
}

__global__ void scatter_pair_input_x_kernel(
    HPRLP_FLOAT *snapshot,
    const HPRLP_FLOAT *sieved_x,
    const int *sieved_to_original,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) snapshot[sieved_to_original[index]] = sieved_x[index];
}

__global__ void scatter_fixed_bounds_kernel(
    HPRLP_FLOAT *x,
    HPRLP_FLOAT *x_bar,
    HPRLP_FLOAT *x_hat,
    HPRLP_FLOAT *last_x,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    const std::uint8_t *mask,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    HPRLP_FLOAT value;
    if (mask[index] == HPRLP_XBAR_AT_LOWER) {
        value = lower[index];
    } else if (mask[index] == HPRLP_XBAR_AT_UPPER) {
        value = upper[index];
    } else {
        return;
    }
    x[index] = value;
    x_bar[index] = value;
    x_hat[index] = value;
    last_x[index] = value;
}

__global__ void fixed_values_from_mask_kernel(
    HPRLP_FLOAT *fixed_values,
    const std::uint8_t *mask,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int n) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= n) return;
    fixed_values[index] =
        mask[index] == HPRLP_XBAR_AT_LOWER ? lower[index] :
        (mask[index] == HPRLP_XBAR_AT_UPPER ? upper[index] : 0.0);
}

__global__ void restore_delta_fixed_values_kernel(
    HPRLP_FLOAT *fixed_values,
    const int *delta_to_original,
    const std::uint8_t *delta_old_mask,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int delta_count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= delta_count) return;
    const int column = delta_to_original[index];
    fixed_values[column] =
        delta_old_mask[index] == HPRLP_XBAR_AT_LOWER ? lower[column] :
        (delta_old_mask[index] == HPRLP_XBAR_AT_UPPER ? upper[column] : 0.0);
}

template <typename SievedOffset, typename OriginalOffset,
          typename OriginalIndex, typename SievedIndex>
__global__ void copy_selected_csr_rows_kernel(
    SievedIndex *sieved_columns,
    HPRLP_FLOAT *sieved_values,
    const SievedOffset *sieved_row_ptr,
    const int *free_to_original,
    const OriginalOffset *original_row_ptr,
    const OriginalIndex *original_columns,
    const HPRLP_FLOAT *original_values,
    int free_count) {
    const int sieved_row = blockIdx.x;
    if (sieved_row >= free_count) return;
    const int original_row = free_to_original[sieved_row];
    const std::int64_t original_begin = original_row_ptr[original_row];
    const std::int64_t original_end = original_row_ptr[original_row + 1];
    const std::int64_t sieved_begin = sieved_row_ptr[sieved_row];
    for (std::int64_t offset = threadIdx.x;
         original_begin + offset < original_end;
         offset += blockDim.x) {
        sieved_columns[sieved_begin + offset] = static_cast<SievedIndex>(
            original_columns[original_begin + offset]);
        sieved_values[sieved_begin + offset] =
            original_values[original_begin + offset];
    }
}

__global__ void sieved_u16_indices_kernel(
    std::uint16_t *sieved_indices,
    const int *csr_indices,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        sieved_indices[index] =
            static_cast<std::uint16_t>(csr_indices[index]);
    }
}

__global__ void pack_signed_split_u16_kernel(
    std::uint16_t *sieved_indices,
    std::uint8_t *sieved_negative,
    const int *csr_indices,
    const HPRLP_FLOAT *csr_values,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        sieved_indices[index] =
            static_cast<std::uint16_t>(csr_indices[index]);
        sieved_negative[index] = csr_values[index] < 0.0 ? 1 : 0;
    }
}

__global__ void pack_signed_entries_u16_kernel(
    std::uint16_t *packed_entries,
    const int *csr_indices,
    const HPRLP_FLOAT *csr_values,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        packed_entries[index] =
            static_cast<std::uint16_t>(csr_indices[index]) |
            (csr_values[index] < 0.0 ? 0x8000u : 0u);
    }
}

__global__ void pack_signed_entries_u32_kernel(
    std::uint32_t *packed_entries,
    const int *csr_indices,
    const HPRLP_FLOAT *csr_values,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        packed_entries[index] =
            static_cast<std::uint32_t>(csr_indices[index]) |
            (csr_values[index] < 0.0 ? 0x80000000u : 0u);
    }
}

__global__ void copy_selected_packed_dictionary_rows_kernel(
    std::uint32_t *sieved_entries,
    const int *sieved_row_ptr,
    const int *selected_to_original,
    const int *original_row_ptr,
    const std::uint32_t *original_entries,
    int selected_row_count) {
    const int selected_row = blockIdx.x;
    if (selected_row >= selected_row_count) return;
    const int original_row = selected_to_original[selected_row];
    const int sieved_begin = sieved_row_ptr[selected_row];
    const int original_begin = original_row_ptr[original_row];
    const int count = sieved_row_ptr[selected_row + 1] - sieved_begin;
    for (int offset = threadIdx.x; offset < count; offset += blockDim.x) {
        sieved_entries[sieved_begin + offset] =
            original_entries[original_begin + offset];
    }
}

__global__ void scatter_original_to_selected_rows_kernel(
    int *original_to_selected,
    const int *selected_to_original,
    int selected_count) {
    const int selected_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (selected_row < selected_count) {
        original_to_selected[selected_to_original[selected_row]] =
            selected_row;
    }
}

// Row sieving filters the constraint index of AT while leaving every x
// row intact.  Preserve the full operator's dictionary code exactly and
// rewrite only the packed constraint index into sieved-row coordinates.
__global__ void filter_packed_dictionary_AT_rows_kernel(
    std::uint32_t *sieved_entries,
    const int *sieved_row_ptr,
    const int *original_row_ptr,
    const std::uint32_t *original_entries,
    const int *original_to_selected,
    unsigned code_bits,
    int row_count) {
    const int row = blockIdx.x;
    if (row >= row_count || threadIdx.x != 0) return;
    const std::uint32_t code_mask = code_bits == 0
        ? 0u : ((UINT32_C(1) << code_bits) - 1u);
    int output = sieved_row_ptr[row];
    for (int entry = original_row_ptr[row];
         entry < original_row_ptr[row + 1]; ++entry) {
        const std::uint32_t packed = original_entries[entry];
        const int original_constraint =
            static_cast<int>(packed >> code_bits);
        const int selected_constraint =
            original_to_selected[original_constraint];
        if (selected_constraint >= 0) {
            sieved_entries[output++] =
                (static_cast<std::uint32_t>(selected_constraint)
                 << code_bits) |
                (packed & code_mask);
        }
    }
}

__global__ void gather_sieved_row_backend_state_kernel(
    HPRLP_FLOAT *sieved_inverse_row_norm,
    HPRLP_FLOAT *sieved_scaled_y,
    std::uint8_t *sieved_bound_type,
    const HPRLP_FLOAT *inverse_row_norm,
    const HPRLP_FLOAT *y,
    const std::uint8_t *bound_type,
    const int *active_to_original,
    int active_count) {
    const int sieved_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (sieved_row >= active_count) return;
    const int original_row = active_to_original[sieved_row];
    const HPRLP_FLOAT inverse_norm = inverse_row_norm[original_row];
    if (sieved_inverse_row_norm != nullptr) {
        sieved_inverse_row_norm[sieved_row] = inverse_norm;
    }
    if (sieved_scaled_y != nullptr) {
        sieved_scaled_y[sieved_row] = y[original_row] * inverse_norm;
    }
    if (sieved_bound_type != nullptr) {
        sieved_bound_type[sieved_row] = bound_type[original_row];
    }
}

__global__ void repack_uniform_degree_dictionary_rows_soa_kernel(
    const std::uint32_t *source,
    std::uint32_t *destination,
    int row_count,
    int degree,
    int entry_count) {
    const int output_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_index >= entry_count) return;
    const int position = output_index / row_count;
    const int row = output_index - position * row_count;
    destination[output_index] = source[row * degree + position];
}

__global__ void build_dictionary_code_translation_kernel(
    std::uint32_t *translation,
    const HPRLP_FLOAT *source_dictionary,
    int source_dictionary_size,
    const HPRLP_FLOAT *target_dictionary,
    int target_dictionary_size) {
    const int source_code = blockIdx.x * blockDim.x + threadIdx.x;
    if (source_code >= source_dictionary_size) return;
    const unsigned long long source_bits =
        __double_as_longlong(source_dictionary[source_code]);
    std::uint32_t target_code = UINT32_MAX;
    for (int candidate = 0; candidate < target_dictionary_size;
         ++candidate) {
        if (__double_as_longlong(target_dictionary[candidate]) ==
            source_bits) {
            target_code = static_cast<std::uint32_t>(candidate);
            break;
        }
    }
    translation[source_code] = target_code;
}

__global__ void pack_sieved_dictionary_A_from_AT_kernel(
    std::uint32_t *sieved_entries,
    const int *sieved_A_row_ptr,
    const int *sieved_A_col_index,
    const int *sieved_AT_row_ptr,
    const int *sieved_AT_col_index,
    const std::uint32_t *sieved_AT_entries,
    const std::uint32_t *code_translation,
    unsigned AT_code_bits,
    unsigned A_code_bits,
    int row_count) {
    const int row = blockIdx.x;
    if (row >= row_count) return;
    const std::uint32_t AT_code_mask = AT_code_bits == 0
        ? 0u
        : ((UINT32_C(1) << AT_code_bits) - 1u);
    const std::uint32_t A_code_mask = A_code_bits == 0
        ? 0u
        : ((UINT32_C(1) << A_code_bits) - 1u);
    for (int sieved_entry = sieved_A_row_ptr[row] + threadIdx.x;
         sieved_entry < sieved_A_row_ptr[row + 1];
         sieved_entry += blockDim.x) {
        const int sieved_col = sieved_A_col_index[sieved_entry];
        int left = sieved_AT_row_ptr[sieved_col];
        int right = sieved_AT_row_ptr[sieved_col + 1];
        const int source_end = right;
        while (left < right) {
            const int middle = left + (right - left) / 2;
            if (sieved_AT_col_index[middle] < row) {
                left = middle + 1;
            } else {
                right = middle;
            }
        }
        const std::uint32_t source_code =
            left < source_end && sieved_AT_col_index[left] == row
            ? sieved_AT_entries[left] & AT_code_mask : UINT32_MAX;
        const std::uint32_t translated_code = source_code != UINT32_MAX
            ? code_translation[source_code] : UINT32_MAX;
        const std::uint32_t code = translated_code != UINT32_MAX
            ? translated_code & A_code_mask : 0u;
        sieved_entries[sieved_entry] =
            (static_cast<std::uint32_t>(sieved_col) << A_code_bits) | code;
    }
}

__global__ void gather_selected_values_kernel(
    HPRLP_FLOAT *selected_values,
    const HPRLP_FLOAT *full_values,
    const int *selected_to_original,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        selected_values[index] = full_values[selected_to_original[index]];
    }
}

__global__ void build_scaled_fixed_delta_kernel(
    HPRLP_FLOAT *scaled_fixed,
    const HPRLP_FLOAT *inverse_col_norm,
    const std::uint8_t *old_mask,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const HPRLP_FLOAT fixed =
        old_mask[index] == HPRLP_XBAR_AT_LOWER ? lower[index] :
        (old_mask[index] == HPRLP_XBAR_AT_UPPER ? upper[index] : 0.0);
    scaled_fixed[index] = fixed * inverse_col_norm[index];
}

__global__ void build_unscaled_delta_input_kernel(
    HPRLP_FLOAT *input,
    const HPRLP_FLOAT *x_hat,
    const std::uint8_t *old_mask,
    const HPRLP_FLOAT *lower,
    const HPRLP_FLOAT *upper,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const HPRLP_FLOAT fixed =
        old_mask[index] == HPRLP_XBAR_AT_LOWER ? lower[index] :
        (old_mask[index] == HPRLP_XBAR_AT_UPPER ? upper[index] : 0.0);
    input[index] = x_hat[index] - fixed;
}

__global__ void add_fixed_shift_kernel(
    HPRLP_FLOAT *values,
    const HPRLP_FLOAT *shift,
    int count) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) values[index] += shift[index];
}
