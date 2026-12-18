// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Launch bounded sieved graph batches and record the actual completed work.

int hprlp_launch_sieved_matrix_iterations(
    HPRLP_workspace_gpu *workspace,
    int iteration,
    int restart_flag,
    int requested_iterations) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return 1;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (!state->active || state->sieving_epoch_pending) return 1;
    if (state->mode == HPRLP_sieved_mode::Rows) {
        if (state->row_graph_exec == nullptr || restart_flag > 0) {
            const HPRLP_sieved_profile_token graph_profile =
                begin_sieved_stage_profile(workspace, state);
            capture_sieved_row_graphs(workspace, state);
            finish_sieved_stage_profile(
                workspace, graph_profile, &state->profile_graph_capture);
        }
        const bool launch_batch =
            requested_iterations == HPRLP_NORMAL_GRAPH_BATCH_SIZE &&
            state->row_graph_exec_batch != nullptr;
        const int launched_iterations = launch_batch
            ? HPRLP_NORMAL_GRAPH_BATCH_SIZE : 1;
        CUDA_CHECK(cudaGraphLaunch(
            launch_batch ? state->row_graph_exec_batch
                         : state->row_graph_exec,
            workspace->stream));
        state->full_dirty = state->use_sieved_row_y;
        state->row_active_iterations += launched_iterations;
        state->row_active_iteration_sum +=
            static_cast<long double>(state->row_active_count) *
            launched_iterations;
        state->row_nnz_iteration_sum +=
            static_cast<long double>(
                state->row_A.numElements +
                state->row_delta_A.numElements) *
            launched_iterations;
        state->row_minimum_active = std::min(
            state->row_minimum_active,
            static_cast<long long>(state->row_active_count));
        state->row_minimum_nnz = std::min(
            state->row_minimum_nnz,
            static_cast<long long>(state->row_A.numElements) +
                state->row_delta_A.numElements);
        if (state->row_delta_count > 0) {
            const long long per_iteration =
                2LL * state->row_delta_A.numElements +
                state->row_delta_count;
            const long long limit = std::numeric_limits<long long>::max();
            const long long batch_work = per_iteration >
                    limit / launched_iterations
                ? limit : per_iteration * launched_iterations;
            state->row_delta_work_accum =
                state->row_delta_work_accum > limit - batch_work
                ? limit : state->row_delta_work_accum + batch_work;
        }
        return launched_iterations;
    }
    if (state->graph == nullptr || restart_flag > 0) {
        const HPRLP_sieved_profile_token graph_profile =
            begin_sieved_stage_profile(workspace, state);
        capture_sieved_graphs(workspace, state);
        finish_sieved_stage_profile(
            workspace, graph_profile, &state->profile_graph_capture);
    }
    if(state->graph_exec) profile_sieved_graph(workspace, state, iteration);
    const bool launch_batch =
        requested_iterations == HPRLP_NORMAL_GRAPH_BATCH_SIZE &&
        state->graph_exec_batch != nullptr;
    const int launched_iterations = launch_batch
        ? HPRLP_NORMAL_GRAPH_BATCH_SIZE : 1;
    if(state->graph_exec) {
        CUDA_CHECK(cudaGraphLaunch(
            launch_batch ? state->graph_exec_batch : state->graph_exec,
            workspace->stream));
    } else {
        snapshot_sieved_pair_input(workspace,state);
        enqueue_sieved_production_iteration_body(workspace,state);
        advance_halpern_factors(workspace);
    }
    if (state->defer_empty_rows_to_observation) {
        state->deferred_empty_pending_iterations += launched_iterations;
    }
    state->active_iterations += launched_iterations;
    const long long active_columns =
        static_cast<long long>(state->base_count) + state->delta_count;
    const long long active_nnz =
        state->base_sieved_nnz + state->delta_nnz;
    state->active_column_iteration_sum +=
        static_cast<long double>(active_columns) * launched_iterations;
    state->active_nnz_iteration_sum +=
        static_cast<long double>(active_nnz) * launched_iterations;
    state->minimum_active_columns =
        std::min(state->minimum_active_columns, active_columns);
    state->minimum_active_nnz =
        std::min(state->minimum_active_nnz, active_nnz);
    state->full_dirty = true;
    const long long delta_count =
        static_cast<long long>(state->delta_count);
    if (delta_count > 0) {
        const long long per_iteration =
            2 * state->delta_nnz + delta_count;
        const long long limit = std::numeric_limits<long long>::max();
        const long long batch_work = per_iteration >
                limit / launched_iterations
            ? limit : per_iteration * launched_iterations;
        state->delta_work_accum = state->delta_work_accum >
                limit - batch_work
            ? limit : state->delta_work_accum + batch_work;
    }
    return launched_iterations;
}


bool hprlp_sieved_matrix_active(const HPRLP_workspace_gpu *workspace) {
    return workspace != nullptr && workspace->sieved_matrix != nullptr &&
        !workspace->sieved_matrix->sieving_epoch_pending &&
        workspace->sieved_matrix->active;
}
