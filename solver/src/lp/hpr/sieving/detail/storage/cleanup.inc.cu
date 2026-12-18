// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Column graph, descriptor and base/delta ownership teardown.

void destroy_sieved_graph(HPRLP_sieved_matrix_state *state) {
    if (state->graph_exec_batch) {
        cudaGraphExecDestroy(state->graph_exec_batch);
        state->graph_exec_batch = nullptr;
    }
    if (state->graph_batch) {
        cudaGraphDestroy(state->graph_batch);
        state->graph_batch = nullptr;
    }
    if (state->graph_exec) {
        cudaGraphExecDestroy(state->graph_exec);
        state->graph_exec = nullptr;
    }
    if (state->graph) {
        cudaGraphDestroy(state->graph);
        state->graph = nullptr;
    }
}

void destroy_parallel_delta_cusparse_y(
    HPRLP_sieved_matrix_state *state) {
    hprlp_destroy_spmvop(&state->parallel_delta_operation);
    if (state->parallel_delta_ax_descr != nullptr) {
        cusparseDestroyDnVec(state->parallel_delta_ax_descr);
    }
    if (state->parallel_delta_input_descr != nullptr) {
        cusparseDestroyDnVec(state->parallel_delta_input_descr);
    }
    if (state->parallel_delta_A_descr != nullptr) {
        cusparseDestroySpMat(state->parallel_delta_A_descr);
    }
    cudaFree(state->parallel_delta_ax);
    cudaFree(state->parallel_delta_input);
    state->use_parallel_delta_cusparse_y = false;
    state->parallel_delta_input = nullptr;
    state->parallel_delta_ax = nullptr;
    state->parallel_delta_A_descr = nullptr;
    state->parallel_delta_input_descr = nullptr;
    state->parallel_delta_ax_descr = nullptr;
    state->parallel_delta_operation = HPRLP_spmvop{};
}

void destroy_sieved_nonempty_cusparse_y(
    HPRLP_sieved_matrix_state *state) {
    if (state == nullptr) return;
    hprlp_destroy_spmvop(&state->nonempty_A_operation);
    if (state->nonempty_Ax_descr != nullptr) {
        cusparseDestroyDnVec(state->nonempty_Ax_descr);
    }
    if (state->nonempty_x_hat_descr != nullptr) {
        cusparseDestroyDnVec(state->nonempty_x_hat_descr);
    }
    if (state->nonempty_A_descr != nullptr) {
        cusparseDestroySpMat(state->nonempty_A_descr);
    }
    cudaFree(state->nonempty_Ax);
    cudaFree(state->nonempty_A_row_ptr);
    cudaFree(state->original_to_nonempty_A);
    cudaFree(state->nonempty_to_original_A);
    state->use_nonempty_cusparse_y = false;
    state->nonempty_A_count = 0;
    state->nonempty_A_row_ptr = nullptr;
    state->original_to_nonempty_A = nullptr;
    state->nonempty_to_original_A = nullptr;
    state->nonempty_Ax = nullptr;
    state->nonempty_A_descr = nullptr;
    state->nonempty_x_hat_descr = nullptr;
    state->nonempty_Ax_descr = nullptr;
    state->nonempty_A_operation = HPRLP_spmvop{};
}

void reset_delta_workspace_metadata(HPRLP_sieved_matrix_state *state) {
    state->delta_free_to_original = nullptr;
    state->delta_old_mask = nullptr;
    state->delta_A_row_buckets = nullptr;
    state->delta_AT_row_buckets = nullptr;
    state->delta_A_rows_short = nullptr;
    state->delta_A_rows_warp = nullptr;
    state->delta_AT_rows_short = nullptr;
    state->delta_AT_rows_warp = nullptr;
    state->delta_A_short_count = 0;
    state->delta_A_warp_count = 0;
    state->delta_AT_short_count = 0;
    state->delta_AT_warp_count = 0;
    state->delta_x = nullptr;
    state->delta_x_bar = nullptr;
    state->delta_x_hat = nullptr;
    state->delta_last_x = nullptr;
    state->delta_lower = nullptr;
    state->delta_upper = nullptr;
    state->delta_objective = nullptr;
    state->delta_bound_type = nullptr;
    state->delta_signed_AT_entries_u32 = nullptr;
    state->delta_signed_A_entries_u32 = nullptr;
    state->delta_signed_A_nonempty_words = nullptr;
    state->signed_delta_only_rows = nullptr;
    state->signed_delta_only_count = 0;
    state->delta_inverse_col_norm = nullptr;
    state->delta_scaled_x_hat = nullptr;
    state->delta_scaled_fixed = nullptr;
    state->delta_fixed = nullptr;
    state->delta_input = nullptr;
    state->use_parallel_delta_cusparse_y = false;
    state->parallel_delta_input = nullptr;
    state->parallel_delta_ax = nullptr;
    state->parallel_delta_A_descr = nullptr;
    state->parallel_delta_input_descr = nullptr;
    state->parallel_delta_ax_descr = nullptr;
    state->parallel_delta_operation = HPRLP_spmvop{};
    state->delta_nnz = 0;
    state->delta_count = 0;
}

void destroy_delta_workspace(HPRLP_sieved_matrix_state *state) {
    if (state == nullptr) return;
    ++state->sieved_lambda_revision;
    state->sieved_lambda_estimate = {};
    destroy_parallel_delta_cusparse_y(state);
    free_sparse_matrix(&state->delta_A);
    free_sparse_matrix(&state->delta_AT);
    cudaFree(state->delta_free_to_original);
    cudaFree(state->delta_old_mask);
    cudaFree(state->delta_A_row_buckets);
    cudaFree(state->delta_AT_row_buckets);
    cudaFree(state->delta_x);
    cudaFree(state->delta_x_bar);
    cudaFree(state->delta_x_hat);
    cudaFree(state->delta_last_x);
    cudaFree(state->delta_lower);
    cudaFree(state->delta_upper);
    cudaFree(state->delta_objective);
    cudaFree(state->delta_bound_type);
    cudaFree(state->delta_signed_AT_entries_u32);
    cudaFree(state->delta_signed_A_entries_u32);
    cudaFree(state->delta_signed_A_nonempty_words);
    cudaFree(state->delta_inverse_col_norm);
    cudaFree(state->delta_scaled_x_hat);
    cudaFree(state->delta_scaled_fixed);
    cudaFree(state->delta_fixed);
    cudaFree(state->delta_input);
    reset_delta_workspace_metadata(state);
}

void destroy_delta_workspace_async(
    HPRLP_sieved_matrix_state *state, cudaStream_t stream) {
    if (state == nullptr) return;
    ++state->sieved_lambda_revision;
    state->sieved_lambda_estimate = {};
    destroy_parallel_delta_cusparse_y(state);
    free_sparse_matrix_async(&state->delta_A, stream);
    free_sparse_matrix_async(&state->delta_AT, stream);
    auto free_async = [stream](void *pointer) {
        if (pointer) CUDA_CHECK(hprlp_device_free_ordered(pointer, stream));
    };
    free_async(state->delta_free_to_original);
    free_async(state->delta_old_mask);
    free_async(state->delta_A_row_buckets);
    free_async(state->delta_AT_row_buckets);
    free_async(state->delta_x);
    free_async(state->delta_x_bar);
    free_async(state->delta_x_hat);
    free_async(state->delta_last_x);
    free_async(state->delta_lower);
    free_async(state->delta_upper);
    free_async(state->delta_objective);
    free_async(state->delta_bound_type);
    free_async(state->delta_signed_AT_entries_u32);
    free_async(state->delta_signed_A_entries_u32);
    free_async(state->delta_signed_A_nonempty_words);
    free_async(state->delta_inverse_col_norm);
    free_async(state->delta_scaled_x_hat);
    free_async(state->delta_scaled_fixed);
    free_async(state->delta_fixed);
    free_async(state->delta_input);
    reset_delta_workspace_metadata(state);
}

void destroy_sieved_workspace(HPRLP_sieved_matrix_state *state) {
    if (state == nullptr) return;
    destroy_sieved_graph(state);
    destroy_delta_workspace(state);
    destroy_sieved_nonempty_cusparse_y(state);
    destroy_spmv(&state->spmv_A, &state->spmv_AT);
    free_sparse_matrix(&state->A);
    free_sparse_matrix(&state->AT);
    cudaFree(state->A_row_buckets);
    cudaFree(state->AT_row_buckets);
    cudaFree(state->free_to_original);
    cudaFree(state->unit_AT_constraint_index);
    cudaFree(state->signed_AT_constraint_index);
    cudaFree(state->signed_AT_negative);
    cudaFree(state->signed_AT_entries_u16);
    cudaFree(state->signed_AT_entries_u32);
    cudaFree(state->signed_A_entries_u16);
    cudaFree(state->signed_A_entries_u32);
    cudaFree(state->dictionary_AT_entries_u32);
    cudaFree(state->dictionary_AT_entries_soa);
    cudaFree(state->dictionary_A_entries_u32);
    cudaFree(state->dictionary_AT_to_A_code);
    cudaFree(state->signed_AT_row_buckets);
    cudaFree(state->signed_A_row_buckets);
    cudaFree(state->signed_A_empty_row_buckets);
    cudaFree(state->sieved_inverse_col_norm);
    cudaFree(state->sieved_scaled_x_hat);
    // row_fixed_shift borrows the solve-lifetime construction cache. Destroy
    // graphs/operators above before clearing the alias, but retain capacity.
    cudaFree(state->deferred_empty_halpern_factors);
    cudaFree(state->x);
    cudaFree(state->x_bar);
    cudaFree(state->x_hat);
    cudaFree(state->last_x);
    cudaFree(state->lower);
    cudaFree(state->upper);
    cudaFree(state->objective);
    cudaFree(state->bound_type);
    cudaFree(state->ATy);
    cudaFree(state->Ax);
    state->free_to_original = nullptr;
    state->A_row_buckets = nullptr;
    state->AT_row_buckets = nullptr;
    state->A_rows_short = nullptr;
    state->A_rows_warp = nullptr;
    state->AT_rows_short = nullptr;
    state->AT_rows_warp = nullptr;
    state->A_short_count = 0;
    state->A_warp_count = 0;
    state->AT_short_count = 0;
    state->AT_warp_count = 0;
    state->use_unit_factorized = false;
    state->use_unit_active_scatter = false;
    state->use_signed_factorized = false;
    state->use_packed_dictionary_x = false;
    state->use_packed_dictionary = false;
    state->use_fixed_degree_dictionary_x = false;
    state->fixed_degree_dictionary_x_degree = 0;
    state->signed_x_uses_split_u16 = false;
    state->signed_x_uses_scalar = false;
    state->signed_y_uses_combined = false;
    state->signed_y_uses_scalar = false;
    state->signed_AT_uses_u16 = false;
    state->signed_A_uses_u16 = false;
    state->unit_AT_constraint_index = nullptr;
    state->signed_AT_constraint_index = nullptr;
    state->signed_AT_negative = nullptr;
    state->signed_AT_entries_u16 = nullptr;
    state->signed_AT_entries_u32 = nullptr;
    state->signed_A_entries_u16 = nullptr;
    state->signed_A_entries_u32 = nullptr;
    state->dictionary_AT_entries_u32 = nullptr;
    state->dictionary_AT_entries_soa = nullptr;
    state->dictionary_A_entries_u32 = nullptr;
    state->dictionary_AT_to_A_code = nullptr;
    state->signed_AT_row_buckets = nullptr;
    state->signed_A_row_buckets = nullptr;
    state->signed_AT_rows_medium = nullptr;
    state->signed_AT_medium_count = 0;
    state->signed_AT_rows_long = nullptr;
    state->signed_AT_long_count = 0;
    state->signed_A_rows_medium = nullptr;
    state->signed_A_medium_count = 0;
    state->signed_A_rows_long = nullptr;
    state->signed_A_long_count = 0;
    state->signed_A_empty_row_buckets = nullptr;
    state->signed_A_rows_short_nonempty = nullptr;
    state->signed_A_short_nonempty_count = 0;
    state->signed_A_rows_empty = nullptr;
    state->signed_A_empty_count = 0;
    state->use_signed_empty_row_batch = false;
    state->use_dictionary_empty_row_batch = false;
    state->use_cusparse_empty_row_batch = false;
    state->defer_empty_rows_to_observation = false;
    state->deferred_empty_pending_iterations = 0;
    state->sieved_inverse_col_norm = nullptr;
    state->sieved_scaled_x_hat = nullptr;
    state->row_fixed_shift = nullptr;
    state->deferred_empty_halpern_factors = nullptr;
    state->deferred_empty_halpern_capacity = 0;
    state->x = nullptr;
    state->x_bar = nullptr;
    state->x_hat = nullptr;
    state->last_x = nullptr;
    state->lower = nullptr;
    state->upper = nullptr;
    state->objective = nullptr;
    state->bound_type = nullptr;
    state->ATy = nullptr;
    state->Ax = nullptr;
    state->active = false;
    if (state->mode == HPRLP_sieved_mode::Columns) {
        state->mode = HPRLP_sieved_mode::None;
    }
    state->built = false;
    state->full_dirty = false;
    state->base_count = 0;
    state->base_sieved_nnz = 0;
    state->delta_work_accum = 0;
    state->use_unified_support = false;
    state->unified_column_capacity = 0;
    state->unified_nnz_capacity = 0;
    state->unified_nnz_at_repack = 0;
    state->unified_metadata_count = 0;
    state->unified_anchor_pending = false;
}
