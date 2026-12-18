// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Borrowed test view, optional profile output and public result counters.

// ---- Diagnostics and result collection ----
bool hprlp_get_sieved_column_view(
        const HPRLP_workspace_gpu *workspace,
        HPRLP_sieved_column_view *view) {
    if (view == nullptr) return false;
    *view = HPRLP_sieved_column_view{};
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) {
        return false;
    }
    const HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (!state->active || !state->built || state->sieving_epoch_pending ||
        state->mode != HPRLP_sieved_mode::Columns ||
        state->base_count <= 0 || state->A.rowPtr == nullptr ||
        state->AT.rowPtr == nullptr || state->free_to_original == nullptr ||
        state->x_bar_mask == nullptr || state->row_fixed_shift == nullptr) {
        return false;
    }
    view->full_columns = workspace->n;
    view->rows = workspace->m;
    view->base_columns = state->base_count;
    view->delta_columns = state->delta_count;
    view->unified_support = state->use_unified_support;
    view->unified_appends = state->unified_appends;
    view->unified_repacks = state->unified_repacks;
    view->unified_column_capacity = state->unified_column_capacity;
    view->unified_nnz_at_repack = state->unified_nnz_at_repack;
    view->uses_nonempty_cusparse_y = state->use_nonempty_cusparse_y;
    view->defers_empty_rows = state->defer_empty_rows_to_observation;
    view->nonempty_rows = state->nonempty_A_count;
    view->A = &state->A;
    view->AT = &state->AT;
    view->delta_A = state->delta_count > 0 ? &state->delta_A : nullptr;
    view->delta_AT = state->delta_count > 0 ? &state->delta_AT : nullptr;
    view->base_to_original = state->free_to_original;
    view->delta_to_original = state->delta_free_to_original;
    view->full_x_bar_mask = state->x_bar_mask;
    view->x_bar = state->x_bar;
    view->lower = state->lower;
    view->upper = state->upper;
    view->objective = state->objective;
    view->delta_x_bar = state->delta_x_bar;
    view->delta_lower = state->delta_lower;
    view->delta_upper = state->delta_upper;
    view->delta_objective = state->delta_objective;
    view->row_fixed_shift = state->row_fixed_shift;
    return true;
}

void hprlp_print_sieved_matrix_profile(
    const HPRLP_workspace_gpu *workspace) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    const HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (state->unified_appends > 0) {
        std::cout << "  unified support: appends=" << state->unified_appends
                  << " repacks=" << state->unified_repacks << std::endl;
    }
    if (!state->profile_enabled) return;
    const auto print_stage = [](
            const char *name, const HPRLP_sieved_stage_profile &profile) {
        const double total_ms = 1000.0 * profile.seconds;
        const double mean_ms = profile.calls > 0
            ? total_ms / static_cast<double>(profile.calls) : 0.0;
        std::cout << "    " << name << ": calls=" << profile.calls
                  << " total_ms=" << std::fixed << std::setprecision(3)
                  << total_ms << " mean_ms=" << mean_ms << "\n";
    };
    std::cout << "  sieved-maintenance-detail:\n";
    print_stage("backend_autotune", state->profile_backend_autotune);
    print_stage("full_build", state->profile_full_build);
    print_stage("delta_extend", state->profile_delta_extend);
    print_stage("workspace_destroy", state->profile_workspace_destroy);
    print_stage("graph_capture", state->profile_graph_capture);
    print_stage(
        "deferred_empty_flush", state->profile_deferred_empty_flush);
    print_stage("flush_to_full", state->profile_flush_to_full);
    print_stage("gather_from_full", state->profile_gather_from_full);
}

void hprlp_collect_sieved_matrix_results(
    const HPRLP_workspace_gpu *workspace,
    HPRLP_results *results) {
    if (workspace == nullptr || results == nullptr ||
        workspace->sieved_matrix == nullptr) {
        return;
    }
    const HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (state->row_active_iterations > 0) {
        const long double iterations = state->row_active_iterations;
        const long double full_rows = workspace->m;
        const long double full_nnz = workspace->A != nullptr
            ? workspace->A->numElements : 0;
        const double average_row_ratio = full_rows > 0
            ? static_cast<double>(state->row_active_iteration_sum /
                (iterations * full_rows)) : 1.0;
        const double average_nnz_ratio = full_nnz > 0
            ? static_cast<double>(state->row_nnz_iteration_sum /
                (iterations * full_nnz)) : 1.0;
        const double minimum_row_ratio = full_rows > 0
            ? static_cast<double>(state->row_minimum_active / full_rows)
            : 1.0;
        const double minimum_nnz_ratio = full_nnz > 0
            ? static_cast<double>(state->row_minimum_nnz / full_nnz)
            : 1.0;
        std::cout << "Row sieving summary: first_iteration="
                  << state->row_first_iteration
                  << " active_iterations=" << state->row_active_iterations
                  << " rebuilds=" << state->row_rebuilds
                  << " build_time=" << state->row_build_time
                  << " last_active_ratio=" << state->row_last_active_ratio
                  << " average_row_ratio=" << average_row_ratio
                  << " average_nnz_ratio=" << average_nnz_ratio
                  << " minimum_row_ratio=" << minimum_row_ratio
                  << " minimum_nnz_ratio=" << minimum_nnz_ratio
                  << std::endl;
    }
    if (state->restart_mask_checks > 0) {
        std::cout << "Sieved restart mask summary: checks="
                  << state->restart_mask_checks
                  << " resets=" << state->restart_mask_resets << std::endl;
    }
    if (state->deferred_empty_flushes > 0) {
        std::cout << "Sieved deferred empty-row summary: flushes="
                  << state->deferred_empty_flushes
                  << " iterations="
                  << state->deferred_empty_total_iterations << std::endl;
    }
    if (state->row_restart_mask_checks > 0) {
        std::cout << "Sieved row restart mask summary: checks="
                  << state->row_restart_mask_checks
                  << " resets=" << state->row_restart_mask_resets
                  << std::endl;
    }
    results->interior_percentage = workspace->n > 0
        ? 100.0 * static_cast<HPRLP_FLOAT>(state->free_count) / workspace->n
        : 0.0;
    results->sieved_lambda_valid = state->active &&
        state->sieved_lambda_attempt_revision == state->sieved_lambda_revision &&
        state->sieved_lambda_estimate.status == HPRLP_sieved_lambda_status::Converged;
    results->sieved_lambda = results->sieved_lambda_valid
        ? state->sieved_lambda_estimate.value : std::numeric_limits<double>::quiet_NaN();
    results->sieved_lambda_estimates = state->sieved_lambda_estimates;
    results->sieved_lambda_iterations = state->sieved_lambda_iterations;
    results->sieved_lambda_time = state->sieved_lambda_time;
    results->iteration_lambda = workspace->iteration_lambda;
    results->sieved_lambda_engaged = workspace->sieved_lambda_engaged;
    results->sieved_lambda_activations = state->sieved_lambda_activations;
    results->sieved_lambda_retries = state->sieved_lambda_retries;
    results->sieved_activation_checks = state->activation_checks;
    results->sieved_active_iterations = state->active_iterations;
    results->sieved_first_iteration = state->first_iteration;
    results->sieved_rebuilds = state->rebuilds;
    results->sieved_build_time = state->build_time;
    results->sieved_last_trigger_iteration = state->last_trigger_iteration;
    results->sieved_last_free_ratio = state->last_free_ratio;
    results->sieved_last_trigger_residual = state->last_trigger_residual;
    results->sieved_last_trigger_sigma = state->last_trigger_sigma;
    results->sieved_last_free_columns = state->last_free_columns;
    if (state->active_iterations > 0) {
        const long double active_iterations = state->active_iterations;
        const long double full_columns = workspace->n;
        const long double full_nnz = workspace->AT != nullptr
            ? workspace->AT->numElements : 0;
        results->sieved_active_iteration_ratio = results->iter > 0
            ? static_cast<HPRLP_FLOAT>(active_iterations / results->iter)
            : 0.0;
        results->sieved_average_column_ratio = full_columns > 0
            ? static_cast<HPRLP_FLOAT>(
                state->active_column_iteration_sum /
                (active_iterations * full_columns))
            : 0.0;
        results->sieved_average_nnz_ratio = full_nnz > 0
            ? static_cast<HPRLP_FLOAT>(
                state->active_nnz_iteration_sum /
                (active_iterations * full_nnz))
            : 0.0;
        results->sieved_minimum_column_ratio = full_columns > 0
            ? static_cast<HPRLP_FLOAT>(
                state->minimum_active_columns / full_columns)
            : 0.0;
        results->sieved_minimum_nnz_ratio = full_nnz > 0
            ? static_cast<HPRLP_FLOAT>(
                state->minimum_active_nnz / full_nnz)
            : 0.0;
    }
}
