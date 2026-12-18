// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Normal-mask observation and retained restart-cache policy.

// ---- Candidate observation and restart cache policy ----
bool hprlp_refresh_sieved_matrix_mask(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    bool force_refresh) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr ||
        parameters == nullptr || residuals == nullptr) {
        return false;
    }
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (state->sieving_epoch_pending) return false;
    if (state->sieving_epoch_started) {
        // Mathematical membership was already updated from the actual normal
        // X projection. Residual gates may choose physical storage, never
        // clear/reclassify the epoch mask or consume a pending storage delta.
        return state->mask_changed;
    }
    const bool maintenance_active =
        parameters->use_sieved_matrix &&
        residuals->KKTx_and_gap_org_bar < sieved_enter_residual();
    if (!maintenance_active) {
        state->sieved_lambda_rejected_lower_bound =
            std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
        const bool changed = state->mask_started || state->row_mask_started;
        if (changed && workspace->n > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                state->x_bar_mask, HPRLP_XBAR_INTERIOR,
                static_cast<std::size_t>(workspace->n) *
                    sizeof(std::uint8_t),
                workspace->stream));
        }
        state->mask_started = false;
        state->mask_changed = changed;
        state->mask_count_stale = false;
        state->free_count = workspace->n;
        state->recorded_changed_count = 0;
        state->recorded_delta_count = 0;
        if (state->row_mask_started && workspace->m > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                state->y_bar_mask, 1,
                static_cast<std::size_t>(workspace->m) *
                    sizeof(std::uint8_t), workspace->stream));
        }
        state->row_mask_started = false;
        state->row_mask_changed = changed;
        state->row_active_count = workspace->m;
        state->row_stable_count = 0;
        return changed;
    }

    // force_refresh is used only at termination.  Avoid a duplicate recount
    // if the regular refresh on the same checkpoint already produced one.
    if (force_refresh && !state->mask_count_stale) return false;

    const bool row_mask_changed =
        !force_refresh && refresh_sieved_row_mask(workspace, state);

    // During one maintenance epoch update_x_bar_mask_kernel only releases
    // fixed columns; it never fixes an interior column.  Therefore the free
    // ratio cannot fall back below the entry threshold.  Once it blocks
    // sieved mode, keep releasing the remaining fixed mask entries but omit
    // the reduction, host copies, and stream synchronization.  A forced full
    // recount at termination keeps the monotone mask statistics exact.
    const bool entry_ratio_cannot_recover =
        !recompute_sieved_prebuild_mask() &&
        !force_refresh && state->mask_started && !state->built &&
        workspace->n > 0 &&
        static_cast<HPRLP_FLOAT>(state->free_count) / workspace->n >=
            HPRLP_SIEVED_ENTER_RATIO;
    if (entry_ratio_cannot_recover) {
        release_x_bar_mask_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->x_bar_mask, workspace->x_bar,
            workspace->l, workspace->u, workspace->n);
        state->mask_changed = false;
        state->mask_count_stale = true;
        state->recorded_changed_count = 0;
        state->recorded_delta_count = 0;
        return row_mask_changed;
    }

    state->mask_count_stale = false;

    CUDA_CHECK(cudaMemsetAsync(
        state->changed_device, 0, sizeof(int), workspace->stream));
    CUDA_CHECK(cudaMemsetAsync(
        state->changed_count_device, 0, sizeof(int), workspace->stream));
    CUDA_CHECK(cudaMemsetAsync(
        state->delta_count_device, 0, sizeof(int), workspace->stream));
    state->recorded_changed_count = 0;
    state->recorded_delta_count = 0;
    if (workspace->n > 0) {
        if (state->mask_started &&
            !(recompute_sieved_prebuild_mask() && !state->built)) {
            update_x_bar_mask_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->x_bar_mask, workspace->x_bar,
                workspace->l, workspace->u, state->changed_device,
                state->changed_count_device,
                state->free_count_by_warp_device,
                state->delta_count_device, state->delta_indices_device,
                state->delta_old_mask_device, state->built, workspace->n);
        } else {
            initialize_x_bar_mask_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->x_bar_mask, workspace->x_bar,
                workspace->l, workspace->u, state->changed_device,
                state->free_count_by_warp_device, workspace->n);
            state->mask_started = true;
            state->sieved_lambda_rejected_lower_bound =
                std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
        }
        CUDA_CHECK(cub::DeviceReduce::Sum(
            state->free_count_reduce_temp,
            state->free_count_reduce_temp_bytes,
            state->free_count_by_warp_device, state->free_count_device,
            state->free_count_warp_count, workspace->stream));
    } else {
        CUDA_CHECK(cudaMemsetAsync(
            state->free_count_device, 0, sizeof(int), workspace->stream));
    }
    int changed = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &changed, state->changed_device, sizeof(int),
        cudaMemcpyDeviceToHost, workspace->stream));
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
        // update_x_bar_mask_kernel discovers released columns in parallel.
        // The atomic append order is scheduler-dependent and becomes the CSR
        // order of the delta operator, changing floating-point accumulation.
        // Canonicalize each released batch by original column index while
        // carrying its previous-bound tag with it.
        HPRLP_capacity_scratch_allocator capacity_scratch;
        thrust::sort_by_key(
            thrust::cuda::par(capacity_scratch).on(workspace->stream),
            thrust::device_pointer_cast(state->delta_indices_device),
            thrust::device_pointer_cast(
                state->delta_indices_device + state->recorded_delta_count),
            thrust::device_pointer_cast(state->delta_old_mask_device));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }
    state->mask_changed = changed != 0;
    return state->mask_changed || row_mask_changed;
}

void hprlp_maybe_reset_sieved_matrix_mask_on_restart(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    int iteration,
    int restart_flag) {
    if (!sieved_restart_mask_reset_enabled() || restart_flag <= 0 ||
        workspace == nullptr || workspace->sieved_matrix == nullptr ||
        parameters == nullptr || residuals == nullptr ||
        !parameters->use_sieved_matrix ||
        residuals->KKTx_and_gap_org_bar >= sieved_enter_residual()) {
        return;
    }
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    const bool check_columns = workspace->n > 0 &&
        state->built && state->mask_started;
    const bool check_rows = sieved_rows_enabled() && workspace->m > 0 &&
        state->row_built && state->row_mask_started;
    if (!check_columns && !check_rows) return;

    if (check_columns) {
        count_current_interior_by_warp_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            workspace->x_bar, workspace->l, workspace->u,
            state->free_count_by_warp_device, workspace->n);
        CUDA_CHECK(cub::DeviceReduce::Sum(
            state->free_count_reduce_temp,
            state->free_count_reduce_temp_bytes,
            state->free_count_by_warp_device, state->free_count_device,
            state->free_count_warp_count, workspace->stream));
        int fresh_free_count = workspace->n;
        CUDA_CHECK(cudaMemcpyAsync(
            &fresh_free_count, state->free_count_device, sizeof(int),
            cudaMemcpyDeviceToHost, workspace->stream));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        state->restart_mask_checks += 1;
        const int current_free_count = state->free_count;
        const HPRLP_FLOAT recovery = current_free_count > 0
            ? 1.0 - static_cast<HPRLP_FLOAT>(fresh_free_count) /
                        current_free_count
            : 0.0;
        const long long saved_columns =
            static_cast<long long>(current_free_count) - fresh_free_count;
        const bool reset = fresh_free_count < current_free_count &&
            current_free_count >=
                sieved_restart_mask_min_current_columns() &&
            recovery >= sieved_restart_mask_min_recovery() &&
            saved_columns >= sieved_restart_mask_min_saved_columns();
        std::cout << "Sieved restart mask check: iteration=" << iteration
                  << " restart_flag=" << restart_flag
                  << " current_free=" << current_free_count
                  << " fresh_free=" << fresh_free_count
                  << " saved_columns=" << saved_columns
                  << " recovery=" << std::fixed << std::setprecision(5)
                  << recovery
                  << " min_recovery="
                  << sieved_restart_mask_min_recovery()
                  << " min_saved_columns="
                  << sieved_restart_mask_min_saved_columns()
                  << " min_current_columns="
                  << sieved_restart_mask_min_current_columns()
                  << " reset=" << (reset ? "yes" : "no")
                  << std::defaultfloat << std::setprecision(2)
                  << std::endl;
        if (reset) {
            hprlp_flush_sieved_matrix_state(workspace);
            destroy_sieved_workspace(state);
            CUDA_CHECK(cudaMemsetAsync(
                state->x_bar_mask, HPRLP_XBAR_INTERIOR,
                static_cast<std::size_t>(workspace->n) *
                    sizeof(std::uint8_t),
                workspace->stream));
            state->mask_started = false;
            state->mask_changed = true;
            state->mask_count_stale = false;
            state->free_count = workspace->n;
            state->stable_count = 0;
            state->recorded_changed_count = 0;
            state->recorded_delta_count = 0;
            state->last_rebuild_iteration = -1;
            state->restart_mask_resets += 1;
            state->sieved_lambda_rejected_lower_bound =
                std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
        }
    }

    if (check_rows) {
        count_current_active_rows_by_warp_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            workspace->y_bar, workspace->AL, workspace->AU,
            workspace->y_bound_type,
            state->row_active_count_by_warp_device, workspace->m);
        CUDA_CHECK(cub::DeviceReduce::Sum(
            state->row_count_reduce_temp,
            state->row_count_reduce_temp_bytes,
            state->row_active_count_by_warp_device,
            state->row_active_count_device,
            state->row_active_count_warp_count, workspace->stream));
        int fresh_active_count = workspace->m;
        CUDA_CHECK(cudaMemcpyAsync(
            &fresh_active_count, state->row_active_count_device,
            sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        state->row_restart_mask_checks += 1;
        const int current_active_count = state->row_active_count;
        const HPRLP_FLOAT recovery = current_active_count > 0
            ? 1.0 - static_cast<HPRLP_FLOAT>(fresh_active_count) /
                        current_active_count
            : 0.0;
        const long long saved_rows =
            static_cast<long long>(current_active_count) -
            fresh_active_count;
        const bool reset = fresh_active_count < current_active_count &&
            current_active_count >=
                sieved_restart_mask_min_current_columns() &&
            recovery >= sieved_restart_mask_min_recovery() &&
            saved_rows >= sieved_restart_mask_min_saved_columns();
        std::cout << "Sieved row restart mask check: iteration="
                  << iteration << " restart_flag=" << restart_flag
                  << " current_active=" << current_active_count
                  << " fresh_active=" << fresh_active_count
                  << " saved_rows=" << saved_rows
                  << " recovery=" << std::fixed << std::setprecision(5)
                  << recovery
                  << " min_recovery="
                  << sieved_restart_mask_min_recovery()
                  << " min_saved_rows="
                  << sieved_restart_mask_min_saved_columns()
                  << " min_current_rows="
                  << sieved_restart_mask_min_current_columns()
                  << " reset=" << (reset ? "yes" : "no")
                  << std::defaultfloat << std::setprecision(2)
                  << std::endl;
        if (reset) {
            hprlp_flush_sieved_matrix_state(workspace);
            destroy_sieved_row_workspace(state);
            CUDA_CHECK(cudaMemsetAsync(
                state->y_bar_mask, 1,
                static_cast<std::size_t>(workspace->m) *
                    sizeof(std::uint8_t),
                workspace->stream));
            CUDA_CHECK(cudaMemsetAsync(
                state->row_base_mask, 0,
                static_cast<std::size_t>(workspace->m) *
                    sizeof(std::uint8_t),
                workspace->stream));
            state->row_mask_started = false;
            state->row_mask_changed = true;
            state->row_active_count = workspace->m;
            state->row_stable_count = 0;
            state->row_last_rebuild_iteration = -1;
            state->row_restart_mask_resets += 1;
        }
    }
}
