// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Epoch start/suspend, legal membership release and same-pair post-X preparation.

// ---- Column epoch: post-X selection, release, operator preparation ----
void hprlp_prepare_sieving_epoch(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    auto *state = workspace->sieved_matrix;
    // The caller flushed before do_restart changed the anchor. Keep the old
    // mask and operator only as a cache: they are not this epoch's N0 yet.
    state->sieving_epoch_started = true;
    state->sieving_epoch_pending = true;
    state->sieving_epoch_entry_open = false;
    state->sieving_epoch_admitted = false;
    state->unified_anchor_pending = state->use_unified_support;
    state->full_dirty = false;
    state->sieving_metric_bound_valid = false;
    state->sieved_lambda_rejected_lower_bound = NAN;
    state->recorded_changed_count = state->recorded_delta_count = 0;
    workspace->graph_initialized = false;
}

bool hprlp_sieving_epoch_pending(const HPRLP_workspace_gpu *workspace) {
    return workspace && workspace->sieved_matrix &&
        workspace->sieved_matrix->sieving_epoch_pending;
}

void hprlp_suspend_sieving_epoch(HPRLP_workspace_gpu *workspace) {
    if (!workspace || !workspace->sieved_matrix) return;
    // Do not flush here: do_restart may already have installed the new anchor.
    // prepare also invalidates full graphs that captured the fast-X mask hook.
    hprlp_prepare_sieving_epoch(workspace);
    workspace->sieved_matrix->active = false;
}

void hprlp_sieving_finish_epoch_after_x(HPRLP_workspace_gpu *workspace) {
    if (!hprlp_sieving_epoch_pending(workspace)) return;
    auto *state = workspace->sieved_matrix;
    const bool had_operator = state->built;
    if (!state->epoch_candidate_counts_device)
        allocate_device(&state->epoch_candidate_counts_device, 3);
    CUDA_CHECK(cudaMemsetAsync(state->epoch_candidate_counts_device, 0,
        3 * sizeof(unsigned long long), workspace->stream));
    unsigned long long counts[3]{};
    if (workspace->n > 0) {
        if (workspace->AT->rowPtr64) {
            count_epoch_candidates_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
                HPRLP_NUM_THREADS, 0, workspace->stream>>>(state->x_bar_mask,
                workspace->last_x, workspace->x_bar, workspace->l, workspace->u,
                workspace->AT->rowPtr64, state->epoch_candidate_counts_device,
                workspace->n);
        } else {
            count_epoch_candidates_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
                HPRLP_NUM_THREADS, 0, workspace->stream>>>(state->x_bar_mask,
                workspace->last_x, workspace->x_bar, workspace->l, workspace->u,
                workspace->AT->rowPtr, state->epoch_candidate_counts_device,
                workspace->n);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyAsync(counts, state->epoch_candidate_counts_device,
            sizeof(counts), cudaMemcpyDeviceToHost, workspace->stream));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }
    // C is every legal k0 candidate; R is the old fixed set intersected with
    // C, not the unvalidated old set. Choose C only when its additional nnz
    // saving is at least 40% of the operator for R. Compute ceil(2*nnz/5)
    // by quotient/remainder to avoid overflow for wide NNZ counts.
    const unsigned long long retained_operator_nnz =
        static_cast<unsigned long long>(workspace->A->numElements) - counts[1];
    const unsigned long long saved_nnz = counts[0] - counts[1];
    const unsigned long long minimum_saved_nnz =
        2 * (retained_operator_nnz / 5) + (2 * (retained_operator_nnz % 5) + 4) / 5;
    const bool select_candidates = !had_operator ||
        (saved_nnz > 0 && saved_nnz >= minimum_saved_nnz);
    const bool needs_rebuild = had_operator && select_candidates && counts[2] > 0;
    CUDA_CHECK(cudaMemsetAsync(state->changed_count_device, 0, sizeof(int), workspace->stream));
    CUDA_CHECK(cudaMemsetAsync(state->delta_count_device, 0, sizeof(int), workspace->stream));
    state->free_count = 0;
    if (workspace->n > 0) {
        select_epoch_candidates_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
            HPRLP_NUM_THREADS, 0, workspace->stream>>>(state->x_bar_mask,
            workspace->last_x, workspace->x_bar, workspace->l, workspace->u,
            workspace->x, workspace->x_hat, workspace->x_temp,
            select_candidates, had_operator && !needs_rebuild,
            state->changed_count_device, state->free_count_by_warp_device,
            state->delta_count_device, state->delta_indices_device,
            state->delta_old_mask_device, workspace->n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cub::DeviceReduce::Sum(state->free_count_reduce_temp,
            state->free_count_reduce_temp_bytes, state->free_count_by_warp_device,
            state->free_count_device, state->free_count_warp_count, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(&state->free_count, state->free_count_device,
            sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(&state->recorded_changed_count, state->changed_count_device,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(&state->recorded_delta_count, state->delta_count_device,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    if (state->recorded_delta_count > 1) {
        HPRLP_capacity_scratch_allocator capacity_scratch;
        thrust::sort_by_key(thrust::cuda::par(capacity_scratch).on(workspace->stream),
            thrust::device_pointer_cast(state->delta_indices_device),
            thrust::device_pointer_cast(state->delta_indices_device + state->recorded_delta_count),
            thrust::device_pointer_cast(state->delta_old_mask_device));
    }
    CUDA_CHECK(cudaMemsetAsync(state->changed_count_device, 0, sizeof(int), workspace->stream));
    state->sieving_epoch_pending = false;
    state->sieving_epoch_entry_open = true;
    state->mask_started = true;
    state->mask_changed = !had_operator || state->recorded_changed_count > 0;
    state->mask_count_stale = false;
    state->row_mask_started = state->row_mask_changed = false;
    state->row_active_count = workspace->m;
    state->full_dirty = false; // The just-computed full X is authoritative.
    if (state->row_built) destroy_sieved_row_workspace(state);
    if (needs_rebuild) {
        destroy_sieved_workspace(state);
        state->recorded_changed_count = state->recorded_delta_count = 0;
    } else {
        hprlp_sieving_prepare_normal_operator(workspace);
        // Existing delta columns subtract the base's old bound constant.
        // Include those constants while refreshing retained fixed anchors.
        if (state->built) compute_fixed_shift(workspace, state, true);
    }
    if (!state->built) {
        state->stable_count = 0;
        state->last_rebuild_iteration = -1;
        state->active = false;
        state->mode = HPRLP_sieved_mode::None;
    }
}

void hprlp_begin_sieving_epoch(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    state->sieving_epoch_pending = false;
    // Independent map fixtures complete their k0 before consuming this window.
    state->sieving_epoch_entry_open = true;
    state->sieving_epoch_admitted = false;

    // The caller already flushed BEFORE establishing the new anchor. In
    // particular, flushing here would restore stale sieved last_x/state over
    // the anchor just installed by do_restart.
    const bool was_started = state->sieving_epoch_started;
    CUDA_CHECK(cudaMemsetAsync(state->changed_count_device, 0, sizeof(int), workspace->stream));
    if (workspace->n > 0) {
        initialize_epoch_x_mask_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
            HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->x_bar_mask, workspace->last_x, workspace->l, workspace->u,
            state->free_count_by_warp_device, state->changed_count_device, workspace->n);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cub::DeviceReduce::Sum(state->free_count_reduce_temp,
            state->free_count_reduce_temp_bytes, state->free_count_by_warp_device,
            state->free_count_device, state->free_count_warp_count, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(&state->free_count, state->free_count_device,
            sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    } else state->free_count = 0;
    int changes = 0;
    CUDA_CHECK(cudaMemcpyAsync(&changes, state->changed_count_device,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    CUDA_CHECK(cudaMemsetAsync(state->changed_count_device, 0, sizeof(int), workspace->stream));
    workspace->graph_initialized = false;
    const bool changed = !was_started || changes != 0;
    if (changed) {
        destroy_sieved_row_workspace(state);
        destroy_sieved_workspace(state);
        state->stable_count = 0;
        state->last_rebuild_iteration = -1;
        state->mode = HPRLP_sieved_mode::None;
        state->active = false;
    }
    state->sieving_epoch_started = true;
    state->mask_started = true;
    state->mask_changed = changed;
    state->mask_count_stale = false;
    state->recorded_changed_count = state->recorded_delta_count = 0;
    state->row_mask_started = false;
    state->row_mask_changed = false;
    state->row_active_count = workspace->m;
    state->full_dirty = false;
    state->sieving_metric_bound_valid = false;
    state->sieved_lambda_rejected_lower_bound = NAN;
    if (!changed) {
        state->unified_anchor_pending = state->use_unified_support;
        hprlp_sync_sieved_matrix_state_from_full(workspace);
    }

}

bool hprlp_sieving_has_fixed(const HPRLP_workspace_gpu *workspace) {
    return workspace != nullptr && workspace->sieved_matrix != nullptr &&
        !workspace->sieved_matrix->sieving_epoch_pending &&
        workspace->sieved_matrix->sieving_epoch_started &&
        workspace->sieved_matrix->free_count < workspace->n;
}

void hprlp_disable_sieving_for_epoch(HPRLP_workspace_gpu *workspace) {
    if (!workspace || !workspace->sieved_matrix) return;
    auto *state = workspace->sieved_matrix;
    hprlp_flush_sieved_matrix_state(workspace);
    if (state->built) destroy_sieved_workspace(state);
    state->sieving_epoch_entry_open = false;
    state->sieving_epoch_admitted = false;
    state->active = false;
    state->mode = HPRLP_sieved_mode::None;
    // N=empty is a legal subset. Keeping it empty prevents a later checkpoint
    // from inventing a new departure point inside the same Halpern epoch.
    if (workspace->n > 0)
        CUDA_CHECK(cudaMemsetAsync(state->x_bar_mask, HPRLP_XBAR_INTERIOR,
            workspace->n * sizeof(std::uint8_t), workspace->stream));
    state->free_count = workspace->n;
    state->mask_changed = true;
    state->mask_count_stale = false;
    state->recorded_changed_count = state->recorded_delta_count = 0;
    CUDA_CHECK(cudaMemsetAsync(state->changed_count_device, 0, sizeof(int), workspace->stream));
    CUDA_CHECK(cudaMemsetAsync(state->delta_count_device, 0, sizeof(int), workspace->stream));
    workspace->graph_initialized = false;
}

bool hprlp_sieving_full_graph_allowed(const HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr) return false;
    const auto *state = workspace->sieved_matrix;
    if (state && state->sieving_epoch_pending) return false;
    return !workspace->sieved_lambda_engaged &&
        (state == nullptr || !state->sieving_epoch_started || !state->built);
}

void hprlp_sieving_after_fast_x(HPRLP_workspace_gpu *workspace) {
    if (!hprlp_sieving_has_fixed(workspace)) return;
    auto *state = workspace->sieved_matrix;
    release_fast_epoch_mask_kernel<<<HPRLP_NUM_BLOCKS(workspace->n),
        HPRLP_NUM_THREADS, 0, workspace->stream>>>(state->x_bar_mask,
        workspace->x, workspace->last_x, state->changed_count_device, workspace->n);
    CUDA_CHECK(cudaGetLastError());
}

void hprlp_sieving_release_unprofitable(HPRLP_workspace_gpu *workspace) {
    if (!hprlp_sieving_has_fixed(workspace) || workspace->sieved_lambda_engaged) return;
    auto *state = workspace->sieved_matrix;
    if (state->built || static_cast<HPRLP_FLOAT>(state->free_count) / workspace->n <
            sieved_prebuild_enter_ratio()) return;
    // Free columns only grow within an epoch; sieved admission cannot recover.
    // The empty fixed subset is admissible and needs no per-pair maintenance.
    CUDA_CHECK(cudaMemsetAsync(state->x_bar_mask, HPRLP_XBAR_INTERIOR,
        workspace->n * sizeof(std::uint8_t), workspace->stream));
    state->free_count = workspace->n;
    state->mask_changed = true;
    workspace->graph_initialized = false;
}

int hprlp_sieving_free_columns(const HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr) return 0;
    return workspace->sieved_matrix != nullptr &&
        !workspace->sieved_matrix->sieving_epoch_pending &&
        workspace->sieved_matrix->sieving_epoch_started
        ? workspace->sieved_matrix->free_count : workspace->n;
}

const std::uint8_t *hprlp_sieving_mask(
    const HPRLP_workspace_gpu *workspace) {
    return workspace != nullptr && workspace->sieved_matrix != nullptr &&
        !workspace->sieved_matrix->sieving_epoch_pending &&
        workspace->sieved_matrix->sieving_epoch_started
        ? workspace->sieved_matrix->x_bar_mask : nullptr;
}

bool hprlp_sieving_after_normal_x(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return false;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (!state->sieving_epoch_started || state->sieving_epoch_pending) return false;
    CUDA_CHECK(cudaMemsetAsync(
        state->delta_count_device, 0, sizeof(int), workspace->stream));
    state->recorded_changed_count = 0;
    state->recorded_delta_count = 0;
    if (workspace->n <= 0) return false;

    release_epoch_x_mask_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
        workspace->stream>>>(
            state->x_bar_mask, workspace->x_bar, workspace->last_x,
            workspace->x, workspace->x_hat, workspace->x_temp,
            state->changed_count_device, state->free_count_by_warp_device,
            state->delta_count_device, state->delta_indices_device,
            state->delta_old_mask_device, state->built, workspace->n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cub::DeviceReduce::Sum(
        state->free_count_reduce_temp, state->free_count_reduce_temp_bytes,
        state->free_count_by_warp_device, state->free_count_device,
        state->free_count_warp_count, workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        &state->free_count, state->free_count_device, sizeof(int),
        cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        &state->recorded_changed_count, state->changed_count_device,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        &state->recorded_delta_count, state->delta_count_device,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    if (state->recorded_delta_count > 1) {
        HPRLP_capacity_scratch_allocator capacity_scratch;
        thrust::sort_by_key(
            thrust::cuda::par(capacity_scratch).on(workspace->stream),
            thrust::device_pointer_cast(state->delta_indices_device),
            thrust::device_pointer_cast(
                state->delta_indices_device + state->recorded_delta_count),
            thrust::device_pointer_cast(state->delta_old_mask_device));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }
    // Storage consumes this pair's delta in finish_normal. Stability consumes
    // the accumulated logical-change flag at the next residual observation.
    state->mask_changed = state->mask_changed ||
        state->recorded_changed_count > 0;
    if (state->recorded_changed_count > 0) {
        state->sieving_metric_bound_valid = false;
        state->sieving_metric_bound =
            std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    }
    CUDA_CHECK(cudaMemsetAsync(state->changed_count_device, 0, sizeof(int), workspace->stream));
    state->mask_count_stale = false;
    if (state->free_count == workspace->n) workspace->graph_initialized = false;
    return state->recorded_changed_count > 0;
}

void hprlp_sieving_prepare_normal_operator(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (!state->sieving_epoch_started || state->sieving_epoch_pending) return;
    // Full X is authoritative now: never flush the old sieved iterate.
    // The estimator only reads the operator. Gather the accepted iterate and
    // refresh scaled Y after this same pair's Y/Halpern update instead.
    state->full_dirty = false;
    if (state->built && state->recorded_delta_count > 0) {
        const HPRLP_sieved_profile_token delta_profile =
            begin_sieved_stage_profile(workspace, state);
        const bool extended = extend_sieved_delta_workspace(workspace, state);
        finish_sieved_stage_profile(
            workspace, delta_profile, &state->profile_delta_extend);
        if (!extended) {
            const HPRLP_sieved_profile_token destroy_profile =
                begin_sieved_stage_profile(workspace, state);
            destroy_sieved_workspace(state);
            finish_sieved_stage_profile(
                workspace, destroy_profile, &state->profile_workspace_destroy);
            hprlp_disable_sieving_for_epoch(workspace);
        }
    }
    state->recorded_changed_count = 0;
    state->recorded_delta_count = 0;
}

void hprlp_sieving_finish_normal(HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr ||
        !workspace->sieved_matrix->sieving_epoch_started) return;
    hprlp_sieving_prepare_normal_operator(workspace);
    hprlp_sync_sieved_matrix_state_from_full(workspace);
}
