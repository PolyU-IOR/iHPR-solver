// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Public solve-lifetime initialization and cleanup.

// ---- Solve-lifetime allocation and cleanup ----
void hprlp_initialize_sieved_matrix_state(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix != nullptr) return;
    auto *state = new HPRLP_sieved_matrix_state;
    state->profile_enabled = sieved_profile_enabled();
    state->free_count = workspace->n;
    state->last_free_columns = workspace->n;
    state->free_count_warp_count = (workspace->n + 31) / 32;
    allocate_device(&state->x_bar_mask, workspace->n);
    allocate_device(&state->changed_device, 1);
    allocate_device(&state->changed_count_device, 1);
    allocate_device(&state->free_count_device, 1);
    allocate_device(
        &state->free_count_by_warp_device, state->free_count_warp_count);
    allocate_device(&state->delta_count_device, 1);
    allocate_device(&state->delta_indices_device, workspace->n);
    allocate_device(&state->delta_old_mask_device, workspace->n);
    allocate_device(&state->delta_row_bucket_counts_device, 4);
    allocate_device(
        &state->base_row_analysis_device,
        2 * kSievedRowAnalysisFields);
    check_cusparse(
        cusparseCreate(&state->transpose_handle),
        "cusparseCreate sieved transpose");
    check_cusparse(
        cusparseSetStream(state->transpose_handle, workspace->stream),
        "cusparseSetStream sieved transpose");
    if (workspace->n > 0) {
        CUDA_CHECK(cub::DeviceReduce::Sum(
            nullptr, state->free_count_reduce_temp_bytes,
            state->free_count_by_warp_device, state->free_count_device,
            state->free_count_warp_count, workspace->stream));
        if (state->free_count_reduce_temp_bytes > 0) {
            CUDA_CHECK(hprlp_device_malloc_capacity(
                &state->free_count_reduce_temp,
                state->free_count_reduce_temp_bytes));
        }
        CUDA_CHECK(cudaMemsetAsync(
            state->x_bar_mask, HPRLP_XBAR_INTERIOR,
            static_cast<std::size_t>(workspace->n) * sizeof(std::uint8_t),
            workspace->stream));
    }
    if (sieved_rows_enabled()) {
        state->row_active_count = workspace->m;
        state->row_active_count_warp_count = (workspace->m + 31) / 32;
        allocate_device(&state->y_bar_mask, workspace->m);
        allocate_device(&state->row_base_mask, workspace->m);
        allocate_device(&state->row_changed_device, 1);
        allocate_device(&state->row_active_count_device, 1);
        allocate_device(
            &state->row_active_count_by_warp_device,
            state->row_active_count_warp_count);
        if (workspace->m > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                state->y_bar_mask, 1,
                static_cast<std::size_t>(workspace->m) *
                    sizeof(std::uint8_t), workspace->stream));
            CUDA_CHECK(cudaMemsetAsync(
                state->row_base_mask, 0,
                static_cast<std::size_t>(workspace->m) *
                    sizeof(std::uint8_t), workspace->stream));
            CUDA_CHECK(cub::DeviceReduce::Sum(
                nullptr, state->row_count_reduce_temp_bytes,
                state->row_active_count_by_warp_device,
                state->row_active_count_device,
                state->row_active_count_warp_count, workspace->stream));
            if (state->row_count_reduce_temp_bytes > 0) {
                CUDA_CHECK(hprlp_device_malloc_capacity(
                    &state->row_count_reduce_temp,
                    state->row_count_reduce_temp_bytes));
            }
        }
    }
    workspace->sieved_matrix = state;
}

void hprlp_free_sieved_matrix_state(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    hprlp_free_sieved_lambda_workspace(state->sieved_lambda_workspace);
    destroy_sieved_row_workspace(state);
    destroy_sieved_workspace(state);
    cudaFree(state->x_bar_mask);
    cudaFree(state->epoch_candidate_counts_device);
    cudaFree(state->changed_device);
    cudaFree(state->changed_count_device);
    cudaFree(state->free_count_device);
    cudaFree(state->free_count_by_warp_device);
    cudaFree(state->free_count_reduce_temp);
    cudaFree(state->delta_count_device);
    cudaFree(state->delta_indices_device);
    cudaFree(state->delta_old_mask_device);
    cudaFree(state->delta_row_bucket_counts_device);
    cudaFree(state->base_row_analysis_device);
    cudaFree(state->y_bar_mask);
    cudaFree(state->row_base_mask);
    cudaFree(state->row_changed_device);
    cudaFree(state->row_active_count_device);
    cudaFree(state->row_active_count_by_warp_device);
    cudaFree(state->row_count_reduce_temp);
    cudaFree(state->construction_temp);
    if (state->transpose_handle) {
        cusparseDestroy(state->transpose_handle);
    }
    delete state;
    workspace->sieved_matrix = nullptr;
}
