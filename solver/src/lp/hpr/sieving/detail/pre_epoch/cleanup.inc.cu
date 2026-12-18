// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Resource teardown for the retained pre-Note row engine.

void destroy_sieved_row_graph(HPRLP_sieved_matrix_state *state) {
    if (state->row_graph_exec_batch) {
        cudaGraphExecDestroy(state->row_graph_exec_batch);
        state->row_graph_exec_batch = nullptr;
    }
    if (state->row_graph_batch) {
        cudaGraphDestroy(state->row_graph_batch);
        state->row_graph_batch = nullptr;
    }
    if (state->row_graph_exec) {
        cudaGraphExecDestroy(state->row_graph_exec);
        state->row_graph_exec = nullptr;
    }
    if (state->row_graph) {
        cudaGraphDestroy(state->row_graph);
        state->row_graph = nullptr;
    }
}

void destroy_sieved_row_delta_workspace(
    HPRLP_sieved_matrix_state *state) {
    if (state == nullptr) return;
    ++state->sieved_lambda_revision;
    state->sieved_lambda_estimate = {};
    destroy_sieved_row_graph(state);
    free_sparse_matrix(&state->row_delta_A);
    free_sparse_matrix(&state->row_delta_AT);
    cudaFree(state->row_delta_to_original);
    cudaFree(state->row_delta_y);
    cudaFree(state->row_delta_last_y);
    cudaFree(state->row_delta_lower);
    cudaFree(state->row_delta_upper);
    state->row_delta_to_original = nullptr;
    state->row_delta_y = nullptr;
    state->row_delta_last_y = nullptr;
    state->row_delta_lower = nullptr;
    state->row_delta_upper = nullptr;
    state->row_delta_count = 0;
}

void destroy_sieved_row_workspace(HPRLP_sieved_matrix_state *state) {
    if (state == nullptr) return;
    destroy_sieved_row_delta_workspace(state);
    destroy_spmv(&state->row_spmv_A, &state->row_spmv_AT);
    free_sparse_matrix(&state->row_A);
    free_sparse_matrix(&state->row_AT);
    cudaFree(state->row_active_to_original);
    cudaFree(state->row_Ax);
    cudaFree(state->row_A_row_buckets);
    cudaFree(state->row_AT_row_buckets);
    cudaFree(state->row_AT_packed_entries_u32);
    cudaFree(state->row_A_packed_entries_u32);
    cudaFree(state->row_original_to_active);
    cudaFree(state->row_inverse_row_norm);
    cudaFree(state->row_scaled_y);
    cudaFree(state->row_bound_type);
    cudaFree(state->row_AT_special_row_buckets);
    cudaFree(state->row_A_special_row_buckets);
    cudaFree(state->row_y);
    cudaFree(state->row_last_y);
    cudaFree(state->row_lower);
    cudaFree(state->row_upper);
    state->row_active_to_original = nullptr;
    state->row_Ax = nullptr;
    state->row_A_row_buckets = nullptr;
    state->row_AT_row_buckets = nullptr;
    state->row_A_rows_short = nullptr;
    state->row_A_rows_warp = nullptr;
    state->row_A_short_count = 0;
    state->row_A_warp_count = 0;
    state->row_AT_rows_short = nullptr;
    state->row_AT_rows_warp = nullptr;
    state->row_AT_short_count = 0;
    state->row_AT_warp_count = 0;
    state->row_use_fused_x = false;
    state->row_use_fused_y = false;
    state->row_use_signed_x = false;
    state->row_use_signed_y = false;
    state->row_signed_y_uses_combined = false;
    state->row_signed_y_uses_scalar = false;
    state->row_use_packed_dictionary_x = false;
    state->row_use_packed_dictionary_y = false;
    state->row_AT_packed_entries_u32 = nullptr;
    state->row_A_packed_entries_u32 = nullptr;
    state->row_original_to_active = nullptr;
    state->row_inverse_row_norm = nullptr;
    state->row_scaled_y = nullptr;
    state->row_bound_type = nullptr;
    state->row_AT_special_row_buckets = nullptr;
    state->row_A_special_row_buckets = nullptr;
    state->row_AT_rows_medium = nullptr;
    state->row_AT_medium_count = 0;
    state->row_AT_rows_long = nullptr;
    state->row_AT_long_count = 0;
    state->row_A_rows_medium = nullptr;
    state->row_A_medium_count = 0;
    state->row_A_rows_long = nullptr;
    state->row_A_long_count = 0;
    state->row_y = nullptr;
    state->row_last_y = nullptr;
    state->row_lower = nullptr;
    state->row_upper = nullptr;
    state->use_sieved_row_y = false;
    state->row_base_count = 0;
    state->row_delta_work_accum = 0;
    state->row_built = false;
    if (state->mode == HPRLP_sieved_mode::Rows) {
        state->mode = HPRLP_sieved_mode::None;
        state->active = false;
    }
}
