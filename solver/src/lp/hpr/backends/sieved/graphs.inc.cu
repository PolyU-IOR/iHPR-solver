// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Capture sieved update graphs and optional test observations.

void snapshot_sieved_pair_input(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_sieved_matrix_state *state) {
    if (!workspace->pair_observation) return;
    HPRLP_FLOAT *const previous_x = hprlp_pair_input_x(workspace);
    HPRLP_FLOAT *const previous_y = hprlp_pair_input_y(workspace);
    // Full x can be stale while sieved iterations are running. Initialize
    // fixed coordinates from the epoch anchor, then scatter both free sets.
    if (workspace->n > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            previous_x, workspace->last_x,
            static_cast<std::size_t>(workspace->n) * sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
    }
    if (state->base_count > 0) {
        scatter_pair_input_x_kernel<<<
            HPRLP_NUM_BLOCKS(state->base_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
                previous_x, state->x, state->free_to_original,
                state->base_count);
    }
    if (state->delta_count > 0) {
        scatter_pair_input_x_kernel<<<
            HPRLP_NUM_BLOCKS(state->delta_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
                previous_x, state->delta_x, state->delta_free_to_original,
                state->delta_count);
    }
    if (workspace->m > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            previous_y, workspace->y,
            static_cast<std::size_t>(workspace->m) * sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
    }
    hprlp_snapshot_pair_factors(workspace);
}

void capture_sieved_graphs(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    destroy_sieved_graph(state);
    refresh_sieved_factor_scaled_y(workspace, state);

    CUDA_CHECK(cudaStreamBeginCapture(
        workspace->stream, cudaStreamCaptureModeGlobal));
    snapshot_sieved_pair_input(workspace, state);
    enqueue_sieved_production_iteration_body(workspace, state);
    advance_halpern_factors(workspace);
    CUDA_CHECK(cudaStreamEndCapture(workspace->stream, &state->graph));
    if(!hprlp_instantiate_graph_if_capacity(&state->graph_exec,state->graph,"column_sieved")) return;

    CUDA_CHECK(cudaStreamBeginCapture(
        workspace->stream, cudaStreamCaptureModeGlobal));
    HPRLP_FLOAT *const canonical_halpern_factors =
        workspace->halpern_factors;
    prepare_halpern_factor_batch_kernel<<<1, 1, 0, workspace->stream>>>(
        workspace->halpern_inner, canonical_halpern_factors,
        workspace->halpern_factor_batch, HPRLP_NORMAL_GRAPH_BATCH_SIZE);
    if (workspace->pair_observation) {
        // Every Y coordinate is current at this boundary: epoch mode disables
        // deferred/aggregated empty-row updates. Only the last pair needs a
        // snapshot, since host time/iteration limits are tested after launch.
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            if (i + 1 == HPRLP_NORMAL_GRAPH_BATCH_SIZE) {
                snapshot_sieved_pair_input(workspace, state);
            }
            enqueue_sieved_production_iteration_body(workspace, state);
        }
    } else if (state->defer_empty_rows_to_observation) {
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_x_updates(
                workspace, state, state->delta_count > 0);
            enqueue_sieved_nonempty_y_updates_for_deferred_rows(
                workspace, state);
        }
    } else if (state->use_nonempty_cusparse_y) {
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_x_updates(
                workspace, state, state->delta_count > 0);
            enqueue_sieved_nonempty_cusparse_y_updates(
                workspace, state, state->delta_count > 0);
        }
    } else if (state->use_signed_empty_row_batch) {
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_x_updates(
                workspace, state, state->delta_count > 0);
            enqueue_sieved_signed_nonempty_y_updates(workspace, state);
        }
        enqueue_sieved_signed_empty_y_batch(workspace, state);
    } else if (state->use_dictionary_empty_row_batch) {
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_x_updates(
                workspace, state, state->delta_count > 0);
            enqueue_sieved_dictionary_nonempty_y_updates(workspace, state);
        }
        enqueue_sieved_dictionary_empty_y_batch(workspace, state);
    } else if (state->use_cusparse_empty_row_batch) {
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_x_updates(
                workspace, state, state->delta_count > 0);
            enqueue_sieved_generic_nonempty_y_updates(
                workspace, state, state->delta_count > 0);
        }
        enqueue_sieved_generic_empty_y_batch(workspace, state);
    } else {
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_iteration_updates(workspace, state);
        }
    }
    workspace->halpern_factors = canonical_halpern_factors;
    CUDA_CHECK(cudaStreamEndCapture(
        workspace->stream, &state->graph_batch));
    (void)hprlp_instantiate_graph_if_capacity(&state->graph_exec_batch,state->graph_batch,"column_sieved_batch");
}
