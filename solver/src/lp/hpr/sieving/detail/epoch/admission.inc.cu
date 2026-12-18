// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Physical entry, storage extension and rebase decisions; never a new epoch.

// ---- Physical admission and sieved graph execution ----
void hprlp_update_sieved_matrix_mode(
    HPRLP_workspace_gpu *workspace,
    LP_info_gpu *lp,
    Scaling_info *scaling,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    int iteration,
    bool residuals_refreshed,
    bool next_iteration_checks,
    bool epoch_candidate_ready) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr ||
        parameters == nullptr || residuals == nullptr) {
        return;
    }
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (state->sieving_epoch_pending) return;
    const bool epoch_entry = state->sieving_epoch_started &&
        state->sieving_epoch_entry_open;
    if (state->sieving_epoch_started && !epoch_entry &&
        !state->sieving_epoch_admitted) return;
    // Missing fresh evidence at k0 closes this epoch; it cannot defer entry
    // until the residual improves. Initial diagnostic residuals are excluded
    // by the production caller. Existing admitted storage may still be rebased.
    if (!residuals_refreshed) {
        if (epoch_entry) hprlp_disable_sieving_for_epoch(workspace);
        return;
    }
    state->sieving_epoch_entry_open = false;
    state->activation_checks += 1;
    if (state->mask_changed) {
        state->stable_count = 0;
    } else {
        state->stable_count += 1;
    }
    if (state->sieving_epoch_started) {
        // Normal operator preparation already consumed storage deltas. The
        // residual checkpoint alone consumes the logical stability flag.
        state->mask_changed = false;
    }
    if (state->row_mask_changed) {
        state->row_stable_count = 0;
    } else if (state->row_mask_started) {
        state->row_stable_count += 1;
    }
    const bool mask_enabled =
        parameters->use_sieved_matrix && state->mask_started;
    const HPRLP_FLOAT free_ratio = workspace->n > 0
        ? static_cast<HPRLP_FLOAT>(state->free_count) / workspace->n
        : 0.0;
    const HPRLP_FLOAT enter_ratio = state->built
        ? HPRLP_SIEVED_ENTER_RATIO : sieved_prebuild_enter_ratio();
    const char *full_alignment_env =
        std::getenv("HPRLP_SIEVED_FULL_ALIGNMENT");
    const bool force_full_alignment = full_alignment_env != nullptr &&
        std::string(full_alignment_env) != "0";
    const bool column_ready =
        !force_full_alignment &&
        mask_enabled && hprlp_sieving_entry_allowed(
            residuals->KKTx_and_gap_org_bar, state->free_count, workspace->n,
            sieved_enter_residual()) && free_ratio < enter_ratio &&
        (state->stable_count >= HPRLP_SIEVED_ENTER_STABLE ||
         (epoch_entry && epoch_candidate_ready) ||
         free_ratio < HPRLP_SIEVED_ENTER_FAST_RATIO);

    const HPRLP_FLOAT row_ratio = workspace->m > 0
        ? static_cast<HPRLP_FLOAT>(state->row_active_count) / workspace->m
        : 1.0;
    const bool row_ready =
        !state->sieving_epoch_started && sieved_rows_enabled() &&
        !force_full_alignment && mask_enabled &&
        state->row_mask_started && state->row_active_count > 0 &&
        hprlp_sieving_entry_allowed(residuals->KKTx_and_gap_org_bar,
            state->row_active_count, workspace->m, sieved_enter_residual()) &&
        row_ratio < sieved_row_enter_ratio() &&
        (state->row_stable_count >= HPRLP_SIEVED_ENTER_STABLE ||
         row_ratio < HPRLP_SIEVED_ENTER_FAST_RATIO);
    const bool select_rows = row_ready &&
        (!column_ready || row_ratio < free_ratio);

    if (select_rows) {
        if (hprlp_sparse_has_64bit_offsets(workspace->A)) {
            // The wide row path uses cuSPARSE, not int32 packed candidates.
            workspace->sieved_backend_autotune_done = true;
        }
        if (!workspace->sieved_backend_autotune_done) {
            const HPRLP_sieved_profile_token autotune_profile =
                begin_sieved_stage_profile(workspace, state);
            autotune_sieved_update_backends(
                workspace, lp, scaling, parameters);
            finish_sieved_stage_profile(
                workspace, autotune_profile,
                &state->profile_backend_autotune);
        }
        if (state->built) {
            hprlp_flush_sieved_matrix_state(workspace);
            const HPRLP_sieved_profile_token destroy_profile =
                begin_sieved_stage_profile(workspace, state);
            destroy_sieved_workspace(state);
            finish_sieved_stage_profile(
                workspace, destroy_profile,
                &state->profile_workspace_destroy);
        }
        const long long row_rebuild_work =
            2LL * state->row_A.numElements + workspace->n +
            state->row_base_count;
        const bool adaptive_row_rebase_due =
            sieved_adaptive_row_rebase_enabled() && state->row_built &&
            state->row_delta_count > 0 &&
            state->row_delta_work_accum >= row_rebuild_work;
        const bool specialized_row_rebase_due =
            state->row_built && state->row_mask_changed &&
            (hprlp_sparse_has_64bit_offsets(workspace->A) ||
             state->row_use_signed_x ||
             state->row_use_packed_dictionary_x);
        if (specialized_row_rebase_due) {
            // The full-path packed X launchers consume one sieved AT.  Until
            // they accept a second row-delta operator, rebuild the sieved
            // base at the checkpoint so no newly active row can be omitted.
            hprlp_flush_sieved_matrix_state(workspace);
            const HPRLP_sieved_profile_token destroy_profile =
                begin_sieved_stage_profile(workspace, state);
            destroy_sieved_row_workspace(state);
            finish_sieved_stage_profile(
                workspace, destroy_profile,
                &state->profile_workspace_destroy);
            state->row_last_rebuild_iteration = -1;
        } else if (adaptive_row_rebase_due) {
            hprlp_flush_sieved_matrix_state(workspace);
            const HPRLP_sieved_profile_token destroy_profile =
                begin_sieved_stage_profile(workspace, state);
            destroy_sieved_row_workspace(state);
            finish_sieved_stage_profile(
                workspace, destroy_profile,
                &state->profile_workspace_destroy);
        } else if (state->row_built && state->row_mask_changed) {
            hprlp_flush_sieved_matrix_state(workspace);
            const HPRLP_sieved_profile_token delta_profile =
                begin_sieved_stage_profile(workspace, state);
            const bool extended = rebuild_sieved_row_delta_workspace(
                workspace, state);
            finish_sieved_stage_profile(
                workspace, delta_profile, &state->profile_delta_extend);
            if (!extended) {
                hprlp_flush_sieved_matrix_state(workspace);
                const HPRLP_sieved_profile_token destroy_profile =
                    begin_sieved_stage_profile(workspace, state);
                destroy_sieved_row_workspace(state);
                finish_sieved_stage_profile(
                    workspace, destroy_profile,
                    &state->profile_workspace_destroy);
            }
        }
        if (!state->row_built && !next_iteration_checks) {
            const int interval =
                row_ratio < HPRLP_SIEVED_REBUILD_FAST_RATIO
                ? HPRLP_SIEVED_REBUILD_FAST_INTERVAL
                : HPRLP_SIEVED_REBUILD_INTERVAL;
            const bool interval_ready =
                state->row_last_rebuild_iteration < 0 ||
                iteration - state->row_last_rebuild_iteration >= interval;
            if (!interval_ready && !specialized_row_rebase_due) {
                state->active = false;
                state->mode = HPRLP_sieved_mode::None;
                return;
            }
            const HPRLP_sieved_profile_token build_profile =
                begin_sieved_stage_profile(workspace, state);
            build_sieved_row_workspace(
                workspace, state, parameters, iteration);
            finish_sieved_stage_profile(
                workspace, build_profile, &state->profile_full_build);
        }
        state->active = state->row_built;
        state->mode = state->row_built
            ? HPRLP_sieved_mode::Rows : HPRLP_sieved_mode::None;
        if (state->row_built) {
            if (state->row_first_iteration < 0) {
                state->row_first_iteration = iteration;
            }
            state->row_last_active_ratio = row_ratio;
        }
        return;
    }

    if (state->row_built) {
        hprlp_flush_sieved_matrix_state(workspace);
        const HPRLP_sieved_profile_token destroy_profile =
            begin_sieved_stage_profile(workspace, state);
        destroy_sieved_row_workspace(state);
        finish_sieved_stage_profile(
            workspace, destroy_profile, &state->profile_workspace_destroy);
    }

    if (!column_ready) {
        // Before sieved mode is built there is no device workspace to flush
        // or release.  Avoid issuing dozens of cudaFree(nullptr) calls at
        // every residual checkpoint for problems that never enter it.
        if (state->built) {
            hprlp_flush_sieved_matrix_state(workspace);
            const HPRLP_sieved_profile_token destroy_profile =
                begin_sieved_stage_profile(workspace, state);
            destroy_sieved_workspace(state);
            finish_sieved_stage_profile(
                workspace, destroy_profile,
                &state->profile_workspace_destroy);
        }
        state->mode = HPRLP_sieved_mode::None;
        state->active = false;
        if (state->sieving_epoch_started)
            hprlp_disable_sieving_for_epoch(workspace);
        return;
    }
    if (state->first_iteration < 0) state->first_iteration = iteration;
    state->last_trigger_iteration = iteration;
    state->last_free_ratio = free_ratio;
    state->last_trigger_residual = residuals->KKTx_and_gap_org_bar;
    state->last_trigger_sigma = workspace->sigma;

    // Assess accumulated delta work at a fresh residual checkpoint before
    // applying the latest mask delta. This keeps the sparse accumulation
    // path stable between checkpoints.
    const long long delta_count =
        static_cast<long long>(state->delta_count);
    const long long rebuild_work =
        2 * state->base_sieved_nnz + workspace->m + state->base_count;
    const bool adaptive_rebase_due =
        state->built && delta_count > 0 &&
        state->delta_work_accum >= rebuild_work;
    if (adaptive_rebase_due) {
        hprlp_flush_sieved_matrix_state(workspace);
        const HPRLP_sieved_profile_token destroy_profile =
            begin_sieved_stage_profile(workspace, state);
        destroy_sieved_workspace(state);
        finish_sieved_stage_profile(
            workspace, destroy_profile,
            &state->profile_workspace_destroy);
    }

    const bool changed_existing_workspace =
        !state->sieving_epoch_started && state->mask_changed && state->built;
    bool extension_failed = false;
    if (changed_existing_workspace) {
        hprlp_flush_sieved_matrix_state(workspace);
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
                workspace, destroy_profile,
                &state->profile_workspace_destroy);
            extension_failed = true;
        }
    }
    // k0 is necessarily a normal/check pair. Build after its full X even with
    // sieved lambda OFF: otherwise first use would be deferred mid-epoch.
    if (!state->built && (epoch_entry || !next_iteration_checks)) {
        const int interval =
            free_ratio < HPRLP_SIEVED_REBUILD_FAST_RATIO
            ? HPRLP_SIEVED_REBUILD_FAST_INTERVAL
            : HPRLP_SIEVED_REBUILD_INTERVAL;
        const bool interval_ready =
            state->last_rebuild_iteration < 0 ||
            iteration - state->last_rebuild_iteration >= interval;
        if (epoch_entry || interval_ready || extension_failed || adaptive_rebase_due) {
            const HPRLP_sieved_profile_token build_profile =
                begin_sieved_stage_profile(workspace, state);
            build_sieved_workspace(workspace, state, parameters, iteration);
            finish_sieved_stage_profile(
                workspace, build_profile, &state->profile_full_build);
        }
    }
    state->active = state->built;
    state->mode = state->built
        ? HPRLP_sieved_mode::Columns : HPRLP_sieved_mode::None;
    if (state->sieving_epoch_started) {
        state->sieving_epoch_admitted = state->active;
        if (!state->active) hprlp_disable_sieving_for_epoch(workspace);
    }
}
