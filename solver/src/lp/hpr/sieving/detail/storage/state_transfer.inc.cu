// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Materialize deferred rows and move completed iterates between full/sieved storage.

// ---- Full/sieved state handoff and deferred row materialization ----
void materialize_sieved_deferred_empty_rows(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (workspace == nullptr || state == nullptr ||
        state->deferred_empty_pending_iterations <= 0) {
        return;
    }
    const int deferred_iterations =
        state->deferred_empty_pending_iterations;
    const HPRLP_sieved_profile_token profile =
        begin_sieved_stage_profile(workspace, state);
    enqueue_sieved_deferred_empty_rows(
        workspace, state, deferred_iterations);
    finish_sieved_stage_profile(
        workspace, profile, &state->profile_deferred_empty_flush);
    state->deferred_empty_pending_iterations = 0;
    state->deferred_empty_total_iterations += deferred_iterations;
    state->deferred_empty_flushes += 1;
}

void hprlp_flush_sieved_matrix_state(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (state->sieving_epoch_pending) return;
    if (state->mode == HPRLP_sieved_mode::Rows) {
        if (!state->use_sieved_row_y || !state->full_dirty) return;
    } else {
        if (!state->full_dirty &&
            state->deferred_empty_pending_iterations <= 0) return;
        materialize_sieved_deferred_empty_rows(workspace, state);
    }
    const HPRLP_sieved_profile_token profile =
        begin_sieved_stage_profile(workspace, state);
    if (state->mode == HPRLP_sieved_mode::Rows) {
        if (state->row_base_count > 0) {
            scatter_sieved_row_state_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->y, workspace->last_y,
                state->row_y, state->row_last_y,
                state->row_active_to_original, state->row_base_count);
        }
        if (state->row_delta_count > 0) {
            scatter_sieved_row_state_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_delta_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->y, workspace->last_y,
                state->row_delta_y, state->row_delta_last_y,
                state->row_delta_to_original, state->row_delta_count);
        }
        zero_inactive_y_state_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            workspace->y, workspace->last_y,
            state->y_bar_mask, workspace->m);
        state->full_dirty = false;
        finish_sieved_stage_profile(
            workspace, profile, &state->profile_flush_to_full);
        return;
    }
    if (state->base_count > 0) scatter_sieved_state_kernel<<<
        HPRLP_NUM_BLOCKS(state->base_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        workspace->x, workspace->x_bar, workspace->x_hat,
        state->x, state->x_bar, state->x_hat,
        state->free_to_original, state->base_count);
    const int delta_count = state->delta_count;
    if (delta_count > 0) scatter_sieved_state_kernel<<<
        HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        workspace->x, workspace->x_bar, workspace->x_hat,
        state->delta_x, state->delta_x_bar, state->delta_x_hat,
        state->delta_free_to_original, delta_count);
    state->full_dirty = false;
    finish_sieved_stage_profile(
        workspace, profile, &state->profile_flush_to_full);
}

void hprlp_sync_sieved_matrix_state_from_full(
    HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (state->sieving_epoch_pending) return;
    if (!state->active) return;
    if (state->mode == HPRLP_sieved_mode::Rows &&
        !state->use_sieved_row_y) return;
    const HPRLP_sieved_profile_token profile =
        begin_sieved_stage_profile(workspace, state);
    if (state->mode == HPRLP_sieved_mode::Rows) {
        if (state->row_base_count > 0) {
            gather_sieved_row_state_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_y, state->row_last_y,
                state->row_lower, state->row_upper,
                workspace->y, workspace->last_y,
                workspace->AL, workspace->AU,
                state->row_active_to_original, state->row_base_count);
            if (state->row_use_signed_x ||
                state->row_use_packed_dictionary_x) {
                gather_sieved_row_backend_state_kernel<<<
                    HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    nullptr, state->row_scaled_y, nullptr,
                    workspace->inverse_row_norm, workspace->y,
                    workspace->y_bound_type,
                    state->row_active_to_original,
                    state->row_base_count);
            }
        }
        if (state->row_delta_count > 0) {
            gather_sieved_row_state_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_delta_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_delta_y, state->row_delta_last_y,
                state->row_delta_lower, state->row_delta_upper,
                workspace->y, workspace->last_y,
                workspace->AL, workspace->AU,
                state->row_delta_to_original, state->row_delta_count);
        }
        state->full_dirty = false;
        finish_sieved_stage_profile(
            workspace, profile, &state->profile_gather_from_full);
        return;
    }
    if (state->use_unified_support) {
        sync_unified_state_from_full(workspace, state);
    } else if (state->base_count > 0) gather_sieved_state_kernel<<<
        HPRLP_NUM_BLOCKS(state->base_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->x, state->x_bar, state->x_hat, state->last_x,
        state->lower, state->upper, state->objective, state->bound_type,
        workspace->x, workspace->x_bar, workspace->x_hat,
        workspace->last_x, workspace->l, workspace->u, workspace->c,
        workspace->x_bound_type, state->free_to_original,
        state->base_count);
    const int delta_count = state->delta_count;
    if (delta_count > 0) gather_sieved_state_kernel<<<
        HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->delta_x, state->delta_x_bar, state->delta_x_hat,
        state->delta_last_x, state->delta_lower, state->delta_upper,
        state->delta_objective, state->delta_bound_type,
        workspace->x, workspace->x_bar, workspace->x_hat,
        workspace->last_x, workspace->l, workspace->u, workspace->c,
        workspace->x_bound_type, state->delta_free_to_original,
        delta_count);
    refresh_sieved_factor_scaled_y(workspace, state);
    finish_sieved_stage_profile(
        workspace, profile, &state->profile_gather_from_full);
}
