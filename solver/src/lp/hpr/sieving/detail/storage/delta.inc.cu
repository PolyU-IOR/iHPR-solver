// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Extend specialized base/delta storage after monotone column release.

bool extend_sieved_delta_workspace(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (state->use_unified_support)
        return extend_sieved_unified_workspace(workspace, state);
    // The existing delta representation uses int32 entry positions. For a
    // wide source, rebuild the selected CSR at this checkpoint so its own
    // measured nnz determines the new 32/64-bit offset width.
    if (hprlp_sparse_has_64bit_offsets(workspace->AT)) return false;

    const int new_count = state->recorded_delta_count;
    if (!state->built || new_count <= 0 ||
        state->recorded_changed_count != new_count) {
        return false;
    }
    const int previous_count = state->delta_count;
    const int delta_count = previous_count + new_count;
    const int expected_total = state->base_count + delta_count;
    if (state->free_count != expected_total) return false;

    // Stream-ordered allocation removes the synchronous allocation barrier
    // for the specialized/fused delta path. The generic cuSPARSE Y path
    // retains synchronous allocation.
    const bool use_stream_ordered_allocations =
        state->use_unit_factorized || state->use_signed_factorized ||
        state->use_packed_dictionary || state->use_fused_y;
    auto allocate_delta = [&](auto **pointer, std::size_t count) {
        if (use_stream_ordered_allocations) {
            allocate_device_async(pointer, count, workspace->stream);
        } else {
            allocate_device(pointer, count);
        }
    };

    int *accumulated_indices = nullptr;
    std::uint8_t *accumulated_old_mask = nullptr;
    allocate_delta(&accumulated_indices, delta_count);
    allocate_delta(&accumulated_old_mask, delta_count);
    if (previous_count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            accumulated_indices, state->delta_free_to_original,
            static_cast<std::size_t>(previous_count) * sizeof(int),
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            accumulated_old_mask, state->delta_old_mask,
            static_cast<std::size_t>(previous_count) * sizeof(std::uint8_t),
            cudaMemcpyDeviceToDevice, workspace->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(
        accumulated_indices + previous_count, state->delta_indices_device,
        static_cast<std::size_t>(new_count) * sizeof(int),
        cudaMemcpyDeviceToDevice, workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        accumulated_old_mask + previous_count,
        state->delta_old_mask_device,
        static_cast<std::size_t>(new_count) * sizeof(std::uint8_t),
        cudaMemcpyDeviceToDevice, workspace->stream));

    destroy_sieved_graph(state);
    // Delta extensions occur after all preceding work was queued on the same
    // stream. Keep allocation and release stream ordered so growing a small
    // delta does not introduce a device-wide cudaFree/cudaMalloc barrier.
    if (use_stream_ordered_allocations) {
        destroy_delta_workspace_async(state, workspace->stream);
    } else {
        destroy_delta_workspace(state);
    }
    state->delta_free_to_original = accumulated_indices;
    state->delta_old_mask = accumulated_old_mask;
    state->delta_count = delta_count;

    state->delta_AT.row = delta_count;
    state->delta_AT.col = workspace->m;
    allocate_delta(
        &state->delta_AT.rowPtr, static_cast<std::size_t>(delta_count) + 1);
    CUDA_CHECK(cudaMemsetAsync(
        state->delta_AT.rowPtr, 0, sizeof(int), workspace->stream));
    selected_csr_row_lengths_kernel<<<
        HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->delta_AT.rowPtr, state->delta_free_to_original,
        workspace->AT->rowPtr, delta_count);

    std::size_t scan_temp_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, scan_temp_bytes, state->delta_AT.rowPtr + 1,
        state->delta_AT.rowPtr + 1, delta_count, workspace->stream));
    ensure_device_byte_capacity(
        &state->construction_temp,
        &state->construction_temp_capacity,
        scan_temp_bytes);
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        state->construction_temp, scan_temp_bytes,
        state->delta_AT.rowPtr + 1,
        state->delta_AT.rowPtr + 1, delta_count, workspace->stream));

    int delta_nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &delta_nnz, state->delta_AT.rowPtr + delta_count, sizeof(int),
        cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->delta_nnz = delta_nnz;
    state->delta_AT.numElements = delta_nnz;
    allocate_delta(&state->delta_AT.colIndex, delta_nnz);
    allocate_delta(&state->delta_AT.value, delta_nnz);
    if (delta_nnz > 0) copy_selected_csr_rows_kernel<<<
        delta_count, 256, 0, workspace->stream>>>(
        state->delta_AT.colIndex, state->delta_AT.value,
        state->delta_AT.rowPtr, state->delta_free_to_original,
        workspace->AT->rowPtr, workspace->AT->colIndex,
        workspace->AT->value, delta_count);
    transpose_csr(
        state->delta_AT, &state->delta_A, workspace->stream,
        state->transpose_handle, &state->construction_temp,
        &state->construction_temp_capacity, use_stream_ordered_allocations);

    const bool use_signed_delta = state->use_signed_factorized;
    const bool use_empty_row_batch =
        state->use_signed_empty_row_batch ||
        state->use_dictionary_empty_row_batch ||
        state->use_cusparse_empty_row_batch ||
        state->use_nonempty_cusparse_y;
    if (use_empty_row_batch) {
        const std::size_t nonempty_word_count =
            (static_cast<std::size_t>(workspace->m) + 31) / 32;
        allocate_delta(
            &state->delta_signed_A_nonempty_words,
            nonempty_word_count);
        CUDA_CHECK(cudaMemsetAsync(
            state->delta_signed_A_nonempty_words, 0,
            nonempty_word_count * sizeof(std::uint32_t),
            workspace->stream));
        if (workspace->m > 0) {
            mark_nonempty_csr_rows_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->delta_A.rowPtr,
                state->delta_signed_A_nonempty_words,
                workspace->m);
        }
    }
    if (use_signed_delta) {
        allocate_delta(
            &state->delta_signed_AT_entries_u32, state->delta_nnz);
        allocate_delta(
            &state->delta_signed_A_entries_u32, state->delta_nnz);
        if (state->delta_nnz > 0) {
            pack_signed_entries_u32_kernel<<<
                HPRLP_NUM_BLOCKS(state->delta_nnz), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->delta_signed_AT_entries_u32,
                state->delta_AT.colIndex, state->delta_AT.value,
                state->delta_nnz);
            pack_signed_entries_u32_kernel<<<
                HPRLP_NUM_BLOCKS(state->delta_nnz), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->delta_signed_A_entries_u32,
                state->delta_A.colIndex, state->delta_A.value,
                state->delta_nnz);
        }
    }

    allocate_delta(&state->delta_AT_row_buckets, delta_count);
    const std::size_t delta_A_bucket_capacity =
        use_empty_row_batch
        ? static_cast<std::size_t>(delta_nnz)
        : static_cast<std::size_t>(workspace->m);
    allocate_delta(
        &state->delta_A_row_buckets, delta_A_bucket_capacity);
    CUDA_CHECK(cudaMemsetAsync(
        state->delta_row_bucket_counts_device, 0, 4 * sizeof(int),
        workspace->stream));
    build_sieved_row_buckets_kernel<<<
        HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->delta_AT.rowPtr, state->delta_AT_row_buckets,
        state->delta_row_bucket_counts_device, delta_count);
    if (use_empty_row_batch && workspace->m > 0 &&
        delta_nnz > 0) {
        build_delta_only_row_list_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->A.rowPtr, state->delta_A.rowPtr,
            state->delta_A_row_buckets,
            state->delta_row_bucket_counts_device + 2, workspace->m);
    } else if (workspace->m > 0 && !use_empty_row_batch) {
        build_sieved_row_buckets_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->delta_A.rowPtr, state->delta_A_row_buckets,
            state->delta_row_bucket_counts_device + 2, workspace->m);
    }
    int bucket_counts[4] = {};
    CUDA_CHECK(cudaMemcpyAsync(
        bucket_counts, state->delta_row_bucket_counts_device,
        sizeof(bucket_counts), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->delta_AT_short_count = bucket_counts[0];
    state->delta_AT_warp_count = bucket_counts[1];
    state->delta_A_short_count = use_empty_row_batch
        ? 0 : bucket_counts[2];
    state->delta_A_warp_count = use_empty_row_batch
        ? 0 : bucket_counts[3];
    state->delta_AT_rows_short = state->delta_AT_row_buckets;
    state->delta_AT_rows_warp = state->delta_AT_row_buckets +
        (delta_count - state->delta_AT_warp_count);
    state->delta_A_rows_short = use_empty_row_batch
        ? nullptr : state->delta_A_row_buckets;
    state->delta_A_rows_warp =
        !use_empty_row_batch && workspace->m > 0
        ? state->delta_A_row_buckets +
            (workspace->m - state->delta_A_warp_count)
        : nullptr;
    state->signed_delta_only_rows = use_empty_row_batch
        ? state->delta_A_row_buckets : nullptr;
    state->signed_delta_only_count = use_empty_row_batch
        ? bucket_counts[2] : 0;
    allocate_delta(&state->delta_x, delta_count);
    allocate_delta(&state->delta_x_bar, delta_count);
    allocate_delta(&state->delta_x_hat, delta_count);
    allocate_delta(&state->delta_last_x, delta_count);
    allocate_delta(&state->delta_lower, delta_count);
    allocate_delta(&state->delta_upper, delta_count);
    allocate_delta(&state->delta_objective, delta_count);
    allocate_delta(&state->delta_bound_type, delta_count);
    if (use_signed_delta) {
        allocate_delta(&state->delta_inverse_col_norm, delta_count);
        allocate_delta(&state->delta_scaled_x_hat, delta_count);
        allocate_delta(&state->delta_scaled_fixed, delta_count);
    }
    gather_sieved_state_kernel<<<
        HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->delta_x, state->delta_x_bar, state->delta_x_hat,
        state->delta_last_x, state->delta_lower, state->delta_upper,
        state->delta_objective, state->delta_bound_type,
        workspace->x, workspace->x_bar, workspace->x_hat,
        workspace->last_x, workspace->l, workspace->u, workspace->c,
        workspace->x_bound_type, state->delta_free_to_original,
        delta_count);
    if (state->use_nonempty_cusparse_y) {
        allocate_delta(&state->delta_fixed, delta_count);
        const bool parallel_delta =
            delta_count >= kSievedParallelDeltaMinimumColumns &&
            delta_nnz >= kSievedParallelDeltaMinimumNnz;
        if (!parallel_delta &&
            delta_nnz >= kSievedPrecomputedDeltaInputMinimumNnz) {
            allocate_delta(&state->delta_input, delta_count);
        }
        fixed_values_from_mask_kernel<<<
            HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->delta_fixed, state->delta_old_mask,
            state->delta_lower, state->delta_upper, delta_count);
    }
    if (use_signed_delta) {
        gather_selected_values_kernel<<<
            HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->delta_inverse_col_norm, workspace->inverse_col_norm,
            state->delta_free_to_original, delta_count);
        build_scaled_fixed_delta_kernel<<<
            HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->delta_scaled_fixed, state->delta_inverse_col_norm,
            state->delta_old_mask, state->delta_lower, state->delta_upper,
            delta_count);
    }
    prepare_parallel_delta_cusparse_y(workspace, state);
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->last_free_columns = state->free_count;
    return true;
}
