// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Capacity growth, repacking and metadata for the unified fused/cuSPARSE support.

#include "../../../../kernels/sieving/unified_support.inc.cu"
int unified_capacity(int previous, int required, int limit) {
    if (required <= previous) return previous;
    const long long grown = std::max<long long>(
        required, std::max<long long>(256, previous + (previous + 1LL) / 2));
    return static_cast<int>(std::min<long long>(limit, grown));
}

template <typename T>
void grow_unified_buffer(
    T **buffer, std::size_t live_count, std::size_t capacity,
    cudaStream_t stream) {
    T *replacement = nullptr;
    allocate_device(&replacement, capacity);
    try {
        if (live_count > 0) {
            CUDA_CHECK(cudaMemcpyAsync(replacement, *buffer,
                live_count * sizeof(T), cudaMemcpyDeviceToDevice, stream));
        }
        // Base storage uses cudaMalloc, including replacements. cudaFree
        // completes its outstanding prefix copy before retiring the old
        // allocation; no stream-ordered allocation escapes this lifetime.
        CUDA_CHECK(cudaFree(*buffer));
    } catch (...) {
        cudaFree(replacement);
        throw;
    }
    *buffer = replacement;
}

void ensure_unified_column_capacity(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state,
    int count) {
    const int capacity = unified_capacity(
        state->unified_column_capacity, count, workspace->n);
    if (capacity == state->unified_column_capacity) return;
    const std::size_t live = state->base_count;
    const cudaStream_t stream = workspace->stream;
    grow_unified_buffer(&state->free_to_original, live, capacity, stream);
    grow_unified_buffer(&state->AT.rowPtr, live + 1,
        static_cast<std::size_t>(capacity) + 1, stream);
    grow_unified_buffer(&state->AT_row_buckets, 0, capacity, stream);
    grow_unified_buffer(&state->x, live, capacity, stream);
    grow_unified_buffer(&state->x_bar, live, capacity, stream);
    grow_unified_buffer(&state->x_hat, live, capacity, stream);
    grow_unified_buffer(&state->last_x, live, capacity, stream);
    grow_unified_buffer(&state->lower, live, capacity, stream);
    grow_unified_buffer(&state->upper, live, capacity, stream);
    grow_unified_buffer(&state->objective, live, capacity, stream);
    grow_unified_buffer(&state->bound_type, live, capacity, stream);
    // A fused build may never have allocated ATy. Preserve an existing
    // autotune scratch allocation, and allocate it when cuSPARSE needs it.
    if (state->ATy != nullptr || !state->use_fused_x) {
        grow_unified_buffer(&state->ATy, 0, capacity, stream);
    }
    state->unified_column_capacity = capacity;
}

void ensure_unified_nnz_capacity(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state,
    int nnz) {
    const int capacity = unified_capacity(state->unified_nnz_capacity, nnz,
        static_cast<int>(workspace->AT->numElements));
    if (capacity == state->unified_nnz_capacity) return;
    const std::size_t live = static_cast<std::size_t>(state->AT.numElements);
    grow_unified_buffer(&state->AT.colIndex, live, capacity, workspace->stream);
    grow_unified_buffer(&state->AT.value, live, capacity, workspace->stream);
    // A is regenerated from AT, so its old entries need no prefix copy.
    grow_unified_buffer(&state->A.colIndex, 0, capacity, workspace->stream);
    grow_unified_buffer(&state->A.value, 0, capacity, workspace->stream);
    state->unified_nnz_capacity = capacity;
}

void scan_unified_lengths(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state,
    int *lengths, int count) {
    if (count <= 0) return;
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, bytes, lengths, lengths, count, workspace->stream));
    ensure_device_byte_capacity(&state->construction_temp,
        &state->construction_temp_capacity, bytes);
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(state->construction_temp,
        bytes, lengths, lengths, count, workspace->stream));
}

void reorder_unified_support(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state,
    int count) {
    const cudaStream_t stream = workspace->stream;
    count_interior_columns_by_warp_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
        HPRLP_NUM_THREADS, 0, stream>>>(state->x_bar_mask,
        state->free_count_by_warp_device, workspace->n);
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes,
        state->free_count_by_warp_device, state->free_count_by_warp_device,
        state->free_count_warp_count, stream));
    ensure_device_byte_capacity(&state->construction_temp,
        &state->construction_temp_capacity, bytes);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(state->construction_temp, bytes,
        state->free_count_by_warp_device, state->free_count_by_warp_device,
        state->free_count_warp_count, stream));
    scatter_interior_column_indices_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
        HPRLP_NUM_THREADS, 0, stream>>>(state->x_bar_mask,
        state->free_count_by_warp_device, state->free_to_original, workspace->n);
    CUDA_CHECK(cudaMemsetAsync(state->AT.rowPtr, 0, sizeof(int), stream));
    selected_csr_row_lengths_kernel<<<HPRLP_NUM_BLOCKS(count),
        HPRLP_NUM_THREADS, 0, stream>>>(state->AT.rowPtr,
        state->free_to_original, workspace->AT->rowPtr, count);
    scan_unified_lengths(workspace, state, state->AT.rowPtr + 1, count);
    // Reordering invalidates every packed metadata/anchor position. Dynamic
    // values are gathered after this normal pair's Y update, never scattered
    // back over its already-computed canonical X.
    state->unified_metadata_count = 0;
    state->unified_anchor_pending = false;
}

void transpose_unified_support(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state) {
    const sparseMatrix &at = state->AT;
    sparseMatrix &a = state->A;
    a.row = at.col;
    a.col = at.row;
    a.numElements = at.numElements;
    if (at.numElements == 0) {
        CUDA_CHECK(cudaMemsetAsync(a.rowPtr, 0,
            (static_cast<std::size_t>(a.row) + 1) * sizeof(int),
            workspace->stream));
        return;
    }
    check_cusparse(cusparseSetStream(state->transpose_handle, workspace->stream),
        "set unified support transpose stream");
    constexpr cusparseCsr2CscAlg_t algorithm = CUSPARSE_CSR2CSC_ALG1;
    std::size_t bytes = 0;
    check_cusparse(cusparseCsr2cscEx2_bufferSize(state->transpose_handle,
        at.row, at.col, at.numElements, at.value, at.rowPtr, at.colIndex,
        a.value, a.rowPtr, a.colIndex, CUDA_R_64F, CUSPARSE_ACTION_NUMERIC,
        CUSPARSE_INDEX_BASE_ZERO, algorithm, &bytes),
        "unified support transpose buffer size");
    ensure_device_byte_capacity(&state->construction_temp,
        &state->construction_temp_capacity, bytes);
    check_cusparse(cusparseCsr2cscEx2(state->transpose_handle,
        at.row, at.col, at.numElements, at.value, at.rowPtr, at.colIndex,
        a.value, a.rowPtr, a.colIndex, CUDA_R_64F, CUSPARSE_ACTION_NUMERIC,
        CUSPARSE_INDEX_BASE_ZERO, algorithm, state->construction_temp),
        "transpose unified support");
}

void refresh_unified_row_metadata(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state,
    bool retain_empty_batch, bool retain_deferred_empty) {
    const cudaStream_t stream = workspace->stream;
    CUDA_CHECK(cudaMemsetAsync(state->base_row_analysis_device, 0,
        2 * kSievedRowAnalysisFields * sizeof(int), stream));
    analyze_sieved_rows_kernel<<<HPRLP_NUM_BLOCKS(state->base_count),
        HPRLP_NUM_THREADS, 0, stream>>>(state->AT.rowPtr,
        state->AT_row_buckets, state->base_row_analysis_device, state->base_count);
    if (workspace->m > 0) {
        analyze_sieved_rows_kernel<<<HPRLP_NUM_BLOCKS(workspace->m),
            HPRLP_NUM_THREADS, 0, stream>>>(state->A.rowPtr,
            state->A_row_buckets,
            state->base_row_analysis_device + kSievedRowAnalysisFields,
            workspace->m);
    }
    int analysis[2 * kSievedRowAnalysisFields]{};
    CUDA_CHECK(cudaMemcpyAsync(analysis, state->base_row_analysis_device,
        sizeof(analysis), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const int *at = analysis;
    const int *a = analysis + kSievedRowAnalysisFields;
    state->AT_short_count = at[kSievedRowShortCount];
    state->AT_warp_count = at[kSievedRowWarpCount];
    state->AT_rows_short = state->AT_short_count ? state->AT_row_buckets : nullptr;
    state->AT_rows_warp = state->AT_warp_count
        ? state->AT_row_buckets + state->base_count - state->AT_warp_count : nullptr;
    state->A_short_count = a[kSievedRowShortCount];
    state->A_warp_count = a[kSievedRowWarpCount];
    state->A_rows_short = state->A_short_count ? state->A_row_buckets : nullptr;
    state->A_rows_warp = state->A_warp_count
        ? state->A_row_buckets + workspace->m - state->A_warp_count : nullptr;

    state->signed_A_empty_count = a[kSievedRowEmptyCount];
    state->signed_A_short_nonempty_count = a[kSievedRowShortNonemptyCount];
    state->signed_A_rows_short_nonempty = nullptr;
    state->signed_A_rows_empty = nullptr;
    state->use_cusparse_empty_row_batch = retain_empty_batch &&
        state->signed_A_empty_count > 0 && !workspace->pair_observation;
    // Appending support cannot create a new empty row. Retain the existing
    // autotune decision, updating only its row lists; no new empty-row mode or
    // deferred-factor allocation is introduced here.
    if (state->use_cusparse_empty_row_batch) {
        if (state->signed_A_empty_row_buckets == nullptr)
            allocate_device(&state->signed_A_empty_row_buckets, workspace->m);
        CUDA_CHECK(cudaMemsetAsync(state->base_row_analysis_device, 0,
            2 * sizeof(int), stream));
        collect_sieved_empty_short_rows_kernel<<<HPRLP_NUM_BLOCKS(workspace->m),
            HPRLP_NUM_THREADS, 0, stream>>>(state->A.rowPtr,
            state->signed_A_empty_row_buckets, state->base_row_analysis_device,
            workspace->m);
        if (state->signed_A_short_nonempty_count > 0)
            state->signed_A_rows_short_nonempty = state->signed_A_empty_row_buckets;
        state->signed_A_rows_empty = state->signed_A_empty_row_buckets +
            workspace->m - state->signed_A_empty_count;
    }
    state->defer_empty_rows_to_observation = retain_deferred_empty &&
        state->use_cusparse_empty_row_batch;
}

void refresh_unified_metadata_from_full(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state) {
    const int count = state->base_count;
    const int begin = state->unified_metadata_count;
    if (begin < count) {
        gather_unified_metadata_kernel<<<HPRLP_NUM_BLOCKS(count - begin),
            HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->lower, state->upper, state->objective, state->last_x,
            state->bound_type, workspace->l, workspace->u, workspace->c,
            workspace->last_x, workspace->x_bound_type, state->free_to_original,
            begin, count);
    }
    if (state->unified_anchor_pending && begin > 0) {
        gather_selected_values_kernel<<<HPRLP_NUM_BLOCKS(begin),
            HPRLP_NUM_THREADS, 0, workspace->stream>>>(state->last_x,
            workspace->last_x, state->free_to_original, begin);
    }
    state->unified_metadata_count = count;
    state->unified_anchor_pending = false;
}

void sync_unified_state_from_full(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state) {
    refresh_unified_metadata_from_full(workspace, state);
    if (state->base_count > 0) {
        gather_unified_dynamic_kernel<<<HPRLP_NUM_BLOCKS(state->base_count),
            HPRLP_NUM_THREADS, 0, workspace->stream>>>(state->x, state->x_bar,
            state->x_hat, workspace->x, workspace->x_bar, workspace->x_hat,
            state->free_to_original, state->base_count);
    }
    CUDA_CHECK(cudaGetLastError());
    state->full_dirty = false;
}

bool extend_sieved_unified_workspace(
    HPRLP_workspace_gpu *workspace, HPRLP_sieved_matrix_state *state) {
    const int added = state->recorded_delta_count;
    const int previous = state->base_count;
    const long long count64 = static_cast<long long>(previous) + added;
    if (!state->built || !state->use_unified_support || added <= 0 ||
        state->recorded_changed_count != added || state->delta_count != 0 ||
        count64 != state->free_count || count64 > workspace->n ||
        hprlp_sparse_has_64bit_offsets(workspace->AT) ||
        workspace->AT->numElements > std::numeric_limits<int>::max() ||
        state->use_unit_factorized || state->use_signed_factorized ||
        state->use_packed_dictionary_x || state->use_packed_dictionary) {
        return false;
    }
    if (state->deferred_empty_pending_iterations != 0) {
        throw std::runtime_error(
            "unified support append requires materialized deferred Y state");
    }
    const int count = static_cast<int>(count64);
    const int previous_nnz = static_cast<int>(state->AT.numElements);
    const bool retain_empty_batch = state->use_cusparse_empty_row_batch;
    const bool retain_deferred_empty = state->defer_empty_rows_to_observation;
    const cudaStream_t stream = workspace->stream;

    // The caller has flushed the previous sieved pair before its full X.
    // Graphs and all plans that borrow these arrays must go before any growth,
    // reorder or transpose. In particular destroy the nonempty plan before
    // destroy_spmv retires its borrowed shared cuSPARSE handle.
    destroy_sieved_graph(state);
    destroy_sieved_nonempty_cusparse_y(state);
    destroy_spmv(&state->spmv_A, &state->spmv_AT);
    ensure_unified_column_capacity(workspace, state, count);
    CUDA_CHECK(cudaMemcpyAsync(state->free_to_original + previous,
        state->delta_indices_device, static_cast<std::size_t>(added) * sizeof(int),
        cudaMemcpyDeviceToDevice, stream));
    selected_csr_row_lengths_kernel<<<HPRLP_NUM_BLOCKS(added),
        HPRLP_NUM_THREADS, 0, stream>>>(state->AT.rowPtr + previous,
        state->free_to_original + previous, workspace->AT->rowPtr, added);
    unified_add_first_length_offset_kernel<<<1, 1, 0, stream>>>(
        state->AT.rowPtr + previous + 1, previous_nnz);
    scan_unified_lengths(workspace, state, state->AT.rowPtr + previous + 1, added);
    int nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(&nnz, state->AT.rowPtr + count, sizeof(int),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (nnz < previous_nnz || nnz > workspace->AT->numElements) {
        throw std::runtime_error("unified support append has invalid NNZ extent");
    }
    ensure_unified_nnz_capacity(workspace, state, nnz);
    const long long growth = nnz - state->unified_nnz_at_repack;
    const bool repack = growth > 0 && (state->unified_nnz_at_repack == 0 ||
        growth >= (state->unified_nnz_at_repack + 3) / 4);
    if (repack) reorder_unified_support(workspace, state, count);
    if (nnz > 0 && (repack || nnz > previous_nnz)) {
        const int begin = repack ? 0 : previous;
        copy_selected_csr_rows_kernel<<<count - begin, 256, 0, stream>>>(
            state->AT.colIndex, state->AT.value, state->AT.rowPtr + begin,
            state->free_to_original + begin, workspace->AT->rowPtr,
            workspace->AT->colIndex, workspace->AT->value, count - begin);
    }
    state->base_count = count;
    state->AT.row = count;
    state->AT.numElements = nnz;
    state->base_sieved_nnz = nnz;
    state->delta_nnz = 0;
    state->delta_work_accum = 0;
    transpose_unified_support(workspace, state);
    refresh_unified_row_metadata(workspace, state,
        retain_empty_batch, retain_deferred_empty);
    refresh_unified_metadata_from_full(workspace, state);
    // Every support column now contributes its actual x_hat directly. There
    // are no old-bound delta constants to add and later subtract.
    compute_fixed_shift(workspace, state, false);
    prepare_sieved_spmv(workspace, state);
    prepare_sieved_nonempty_cusparse_y(workspace, state);
    CUDA_CHECK(cudaGetLastError());
    // The old base/delta extension invalidated the borrowed spectral view in
    // destroy_delta_workspace. A unified append keeps those allocations, but
    // actual membership growth must still invalidate its cached estimate.
    ++state->sieved_lambda_revision;
    state->sieved_lambda_estimate = {};
    state->last_free_columns = state->free_count;
    state->unified_appends += 1;
    if (repack) {
        state->unified_repacks += 1;
        state->unified_nnz_at_repack = nnz;
    }
    // A repack adds no second revision or completed pair. The caller performs
    // the single post-Y dynamic gather before any sieved update.
    return true;
}
