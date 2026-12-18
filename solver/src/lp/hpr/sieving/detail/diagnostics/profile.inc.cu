// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Opt-in graph/backend timings and comparison diagnostics.

bool sieved_profile_enabled() {
    const char *value = std::getenv("HPRLP_PROFILE_SIEVED");
    if (value == nullptr) return false;
    const std::string setting(value);
    return setting == "1" || setting == "true" || setting == "TRUE" ||
        setting == "yes" || setting == "YES";
}

bool sieved_delta_profile_requested() {
    const char *value = std::getenv("HPRLP_PROFILE_SIEVED_DELTA");
    if (value == nullptr) return false;
    const std::string setting(value);
    return setting == "1" || setting == "true" || setting == "TRUE" ||
           setting == "yes" || setting == "YES";
}

bool sieved_nonempty_cusparse_profile_requested() {
    const char *value =
        std::getenv("HPRLP_PROFILE_SIEVED_NONEMPTY_CUSPARSE");
    if (value == nullptr) return false;
    const std::string setting(value);
    return setting == "1" || setting == "true" || setting == "TRUE" ||
           setting == "yes" || setting == "YES";
}

const std::vector<int> &sieved_profile_iteration_schedule() {
    static const std::vector<int> schedule = []() {
        std::vector<int> result;
        const char *value =
            std::getenv("HPRLP_PROFILE_SIEVED_ITERATIONS");
        if (value == nullptr) return result;
        const std::string setting(value);
        std::size_t begin = 0;
        while (begin < setting.size()) {
            const std::size_t end = setting.find(',', begin);
            const std::string token = setting.substr(
                begin, end == std::string::npos
                    ? std::string::npos : end - begin);
            const int iteration = std::atoi(token.c_str());
            if (iteration >= 0) result.push_back(iteration);
            if (end == std::string::npos) break;
            begin = end + 1;
        }
        return result;
    }();
    return schedule;
}

void profile_sieved_graph(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    int iteration) {
    if (state->profile_done || !state->profile_enabled) return;
    const std::vector<int> &schedule =
        sieved_profile_iteration_schedule();
    const bool uses_schedule = !schedule.empty();
    if (uses_schedule &&
        state->profile_count >= static_cast<int>(schedule.size())) {
        state->profile_done = true;
        return;
    }
    const char *minimum_iteration_setting =
        std::getenv("HPRLP_PROFILE_SIEVED_MIN_ITERATION");
    const int minimum_iteration = uses_schedule
        ? schedule[state->profile_count]
        : (minimum_iteration_setting != nullptr
               ? std::atoi(minimum_iteration_setting) : 0);
    if (iteration < minimum_iteration) return;
    if (sieved_delta_profile_requested() && state->delta_count == 0) return;
    state->profile_count += 1;
    state->profile_done = !uses_schedule ||
        state->profile_count >= static_cast<int>(schedule.size());

    constexpr int repeats = 100;
    const std::size_t base_bytes =
        static_cast<std::size_t>(state->base_count) * sizeof(HPRLP_FLOAT);
    const std::size_t delta_bytes =
        static_cast<std::size_t>(state->delta_count) * sizeof(HPRLP_FLOAT);
    const std::size_t y_bytes =
        static_cast<std::size_t>(workspace->m) * sizeof(HPRLP_FLOAT);

    HPRLP_FLOAT *x_backup = nullptr;
    HPRLP_FLOAT *x_hat_backup = nullptr;
    HPRLP_FLOAT *delta_x_backup = nullptr;
    HPRLP_FLOAT *delta_x_hat_backup = nullptr;
    HPRLP_FLOAT *y_backup = nullptr;
    int *halpern_inner_backup = nullptr;
    HPRLP_FLOAT *halpern_factors_backup = nullptr;
    if (state->base_count > 0) {
        allocate_device(&x_backup, state->base_count);
        allocate_device(&x_hat_backup, state->base_count);
    }
    if (state->delta_count > 0) {
        allocate_device(&delta_x_backup, state->delta_count);
        allocate_device(&delta_x_hat_backup, state->delta_count);
    }
    allocate_device(&y_backup, workspace->m);
    allocate_device(&halpern_inner_backup, 1);
    allocate_device(&halpern_factors_backup, 2);

    auto save_mutable_state = [&]() {
        if (base_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                x_backup, state->x, base_bytes, cudaMemcpyDeviceToDevice,
                workspace->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                x_hat_backup, state->x_hat, base_bytes,
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        if (delta_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                delta_x_backup, state->delta_x, delta_bytes,
                cudaMemcpyDeviceToDevice, workspace->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                delta_x_hat_backup, state->delta_x_hat, delta_bytes,
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            y_backup, workspace->y, y_bytes, cudaMemcpyDeviceToDevice,
            workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            halpern_inner_backup, workspace->halpern_inner, sizeof(int),
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            halpern_factors_backup, workspace->halpern_factors,
            2 * sizeof(HPRLP_FLOAT), cudaMemcpyDeviceToDevice,
            workspace->stream));
    };
    auto restore_mutable_state = [&]() {
        if (base_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                state->x, x_backup, base_bytes, cudaMemcpyDeviceToDevice,
                workspace->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                state->x_hat, x_hat_backup, base_bytes,
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        if (delta_bytes > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                state->delta_x, delta_x_backup, delta_bytes,
                cudaMemcpyDeviceToDevice, workspace->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                state->delta_x_hat, delta_x_hat_backup, delta_bytes,
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(
            workspace->y, y_backup, y_bytes, cudaMemcpyDeviceToDevice,
            workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            workspace->halpern_inner, halpern_inner_backup, sizeof(int),
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            workspace->halpern_factors, halpern_factors_backup,
            2 * sizeof(HPRLP_FLOAT), cudaMemcpyDeviceToDevice,
            workspace->stream));
    };

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    auto time_repeated = [&](const auto &enqueue) {
        CUDA_CHECK(cudaEventRecord(start, workspace->stream));
        for (int repeat = 0; repeat < repeats; ++repeat) enqueue();
        CUDA_CHECK(cudaEventRecord(stop, workspace->stream));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float elapsed = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        return elapsed / repeats;
    };

    save_mutable_state();
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    const float graph_ms = time_repeated([&]() {
        CUDA_CHECK(cudaGraphLaunch(state->graph_exec, workspace->stream));
    });
    restore_mutable_state();
    refresh_sieved_factor_scaled_y(workspace, state);
    refresh_sieved_factor_scaled_x_hat(workspace, state);
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    const float graph_batch_ms = time_repeated([&]() {
        CUDA_CHECK(cudaGraphLaunch(
            state->graph_exec_batch, workspace->stream));
    }) / HPRLP_NORMAL_GRAPH_BATCH_SIZE;
    restore_mutable_state();
    refresh_sieved_factor_scaled_y(workspace, state);
    refresh_sieved_factor_scaled_x_hat(workspace, state);
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

    float x_stage_ms = -1.0f;
    float y_stage_ms = -1.0f;
    float y_nonempty_only_ms = -1.0f;
    float y_empty_batch_ms_per_iteration = -1.0f;
    float y_base_only_ms = -1.0f;
    float y_alternate_ms = -1.0f;
    float y_cusparse_spmv_ms = -1.0f;
    float y_dense_add_shift_ms = -1.0f;
    float y_dense_update_ms = -1.0f;
    float y_nonempty_cusparse_graph_batch_ms = -1.0f;
    float y_nonempty_cusparse_parallel_delta_graph_batch_ms = -1.0f;
    float y_nonempty_cusparse_spmv_ms = -1.0f;
    float y_nonempty_cusparse_update_ms = -1.0f;
    double y_nonempty_cusparse_build_ms = -1.0;
    int y_nonempty_cusparse_rows = -1;
    int y_nonempty_cusparse_delta_only_rows = -1;
    long long y_nonempty_cusparse_x_mismatches = -1;
    long long y_nonempty_cusparse_x_hat_mismatches = -1;
    long long y_nonempty_cusparse_y_mismatches = -1;
    long long y_nonempty_cusparse_scaled_y_mismatches = -1;
    int y_nonempty_cusparse_halpern_mismatches = -1;
    HPRLP_FLOAT y_nonempty_cusparse_max_abs_diff = -1.0;
    HPRLP_FLOAT y_nonempty_cusparse_max_relative_diff = -1.0;
    long long y_nonempty_cusparse_parallel_delta_mismatches = -1;
    HPRLP_FLOAT y_nonempty_cusparse_parallel_delta_max_abs_diff = -1.0;
    HPRLP_FLOAT y_nonempty_cusparse_parallel_delta_max_relative_diff = -1.0;
    float halpern_ms = -1.0f;
    const bool use_delta = state->delta_count > 0;
    if (state->base_count > 0 || use_delta) {
        x_stage_ms = time_repeated([&]() {
            enqueue_sieved_x_updates(workspace, state, use_delta);
        });
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        if (!use_delta && state->use_cusparse_empty_row_batch) {
            y_alternate_ms = time_repeated([&]() {
                enqueue_sieved_generic_nonempty_y_updates(
                    workspace, state, false);
            });
            restore_mutable_state();
            refresh_sieved_factor_scaled_y(workspace, state);
            refresh_sieved_factor_scaled_x_hat(workspace, state);
            CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        }
    }

    y_stage_ms = time_repeated([&]() {
        enqueue_sieved_y_updates(workspace, state, use_delta);
    });
    restore_mutable_state();
    refresh_sieved_factor_scaled_y(workspace, state);
    refresh_sieved_factor_scaled_x_hat(workspace, state);
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

    const bool uses_generic_cusparse_y =
        state->base_count > 0 && !state->use_packed_dictionary &&
        !state->use_signed_factorized && !state->use_unit_active_scatter &&
        !state->use_unit_factorized && !state->use_fused_y;
    if (uses_generic_cusparse_y) {
        CUSPARSE_spmvop_A &a = state->spmv_A;
        y_cusparse_spmv_ms = time_repeated([&]() {
            check_cusparse(hprlp_run_spmvop(
                a.cusparseHandle, a.operation, &a.alpha, &a.beta,
                a.x_hat_cusparseDescr, a.Ax_cusparseDescr,
                a.Ax_cusparseDescr), "profile sieved A SpMVOp");
        });
        y_dense_add_shift_ms = time_repeated([&]() {
            add_fixed_shift_kernel<<<
                (workspace->m + kSievedVectorThreads - 1) /
                    kSievedVectorThreads,
                kSievedVectorThreads, 0, workspace->stream>>>(
                state->Ax, state->row_fixed_shift, workspace->m);
        });
        y_dense_update_ms = time_repeated([&]() {
            update_y_normal_kernel<<<
                (workspace->m + kSievedYThreads - 1) / kSievedYThreads,
                kSievedYThreads, 0, workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU, state->Ax,
                workspace->last_y, workspace->Halpern_params,
                workspace->halpern_factors, workspace->m);
        });
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }

    const bool profile_nonempty_cusparse =
        sieved_nonempty_cusparse_profile_requested();
    if (uses_generic_cusparse_y && profile_nonempty_cusparse &&
        state->defer_empty_rows_to_observation) {
        std::cout << "  sieved nonempty cuSPARSE candidate profile skipped: "
                  << "production defers empty rows" << std::endl;
    }
    if (uses_generic_cusparse_y && profile_nonempty_cusparse &&
        !state->defer_empty_rows_to_observation) {
        const auto candidate_build_started = std::chrono::steady_clock::now();
        int *original_to_nonempty = nullptr;
        int *unused_nonempty_to_original = nullptr;
        int *nonempty_row_ptr = nullptr;
        HPRLP_FLOAT *nonempty_ax = nullptr;
        const int nonempty_count = build_nonempty_row_metadata_gpu(
            state->A.rowPtr, workspace->m, state->A.numElements, false,
            &original_to_nonempty, &unused_nonempty_to_original,
            &nonempty_row_ptr, workspace->stream);
        y_nonempty_cusparse_rows = nonempty_count;
        allocate_device(&nonempty_ax, nonempty_count);

        cusparseHandle_t sieved_handle = nullptr;
        cusparseSpMatDescr_t sieved_matrix = nullptr;
        cusparseDnVecDescr_t sieved_x_hat = nullptr;
        cusparseDnVecDescr_t sieved_ax = nullptr;
        HPRLP_spmvop sieved_operation{};
        HPRLP_FLOAT sieved_alpha = 1.0;
        HPRLP_FLOAT sieved_beta = 0.0;
        check_cusparse(cusparseCreate(&sieved_handle),
                       "create nonempty profile handle");
        check_cusparse(cusparseSetStream(
            sieved_handle, workspace->stream),
            "set nonempty profile stream");
        check_cusparse(cusparseCreateCsr(
            &sieved_matrix, nonempty_count, state->A.col,
            state->A.numElements, nonempty_row_ptr, state->A.colIndex,
            state->A.value, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
            "create nonempty profile A");
        check_cusparse(cusparseCreateDnVec(
            &sieved_x_hat, state->base_count, state->x_hat, CUDA_R_64F),
            "create nonempty profile xhat");
        check_cusparse(cusparseCreateDnVec(
            &sieved_ax, nonempty_count, nonempty_ax, CUDA_R_64F),
            "create nonempty profile Ax");
        check_cusparse(hprlp_prepare_spmvop(
            sieved_handle, sieved_matrix, sieved_x_hat, sieved_ax,
            sieved_ax, CUDA_R_64F, &sieved_operation),
            "prepare nonempty profile A SpMVOp");

        std::uint32_t *candidate_delta_nonempty_words = nullptr;
        int *candidate_delta_only_rows = nullptr;
        int *candidate_delta_only_count_device = nullptr;
        int candidate_delta_only_count = 0;
        if (use_delta) {
            const std::size_t word_count =
                (static_cast<std::size_t>(workspace->m) + 31) / 32;
            allocate_device(
                &candidate_delta_nonempty_words, word_count);
            CUDA_CHECK(cudaMemsetAsync(
                candidate_delta_nonempty_words, 0,
                word_count * sizeof(std::uint32_t), workspace->stream));
            mark_nonempty_csr_rows_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->m), kSievedVectorThreads, 0,
                workspace->stream>>>(
                state->delta_A.rowPtr,
                candidate_delta_nonempty_words, workspace->m);
            const std::size_t delta_only_capacity =
                std::max<std::size_t>(
                    1, static_cast<std::size_t>(state->delta_nnz));
            allocate_device(
                &candidate_delta_only_rows, delta_only_capacity);
            allocate_device(&candidate_delta_only_count_device, 1);
            CUDA_CHECK(cudaMemsetAsync(
                candidate_delta_only_count_device, 0, sizeof(int),
                workspace->stream));
            build_delta_only_row_list_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->m), kSievedVectorThreads, 0,
                workspace->stream>>>(
                state->A.rowPtr, state->delta_A.rowPtr,
                candidate_delta_only_rows,
                candidate_delta_only_count_device, workspace->m);
            CUDA_CHECK(cudaMemcpyAsync(
                &candidate_delta_only_count,
                candidate_delta_only_count_device, sizeof(int),
                cudaMemcpyDeviceToHost, workspace->stream));
            CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        }
        y_nonempty_cusparse_delta_only_rows =
            candidate_delta_only_count;

        HPRLP_FLOAT *candidate_delta_fixed = nullptr;
        HPRLP_FLOAT *candidate_delta_input = nullptr;
        if (use_delta) {
            allocate_device(&candidate_delta_fixed, state->delta_count);
            if (state->delta_nnz >=
                kSievedPrecomputedDeltaInputMinimumNnz) {
                allocate_device(
                    &candidate_delta_input, state->delta_count);
            }
            fixed_values_from_mask_kernel<<<
                HPRLP_NUM_BLOCKS(state->delta_count), kSievedVectorThreads, 0,
                workspace->stream>>>(
                candidate_delta_fixed, state->delta_old_mask,
                state->delta_lower, state->delta_upper,
                state->delta_count);
            if (candidate_delta_input != nullptr) {
                build_unscaled_delta_input_kernel<<<
                    HPRLP_NUM_BLOCKS(state->delta_count), kSievedVectorThreads, 0,
                    workspace->stream>>>(
                    candidate_delta_input, state->delta_x_hat,
                    state->delta_old_mask, state->delta_lower,
                    state->delta_upper, state->delta_count);
            }
        }

        HPRLP_FLOAT *parallel_delta_input = nullptr;
        HPRLP_FLOAT *parallel_delta_ax = nullptr;
        cusparseSpMatDescr_t parallel_delta_matrix = nullptr;
        cusparseDnVecDescr_t parallel_delta_input_descr = nullptr;
        cusparseDnVecDescr_t parallel_delta_ax_descr = nullptr;
        HPRLP_spmvop parallel_delta_operation{};
        if (use_delta) {
            allocate_device(&parallel_delta_input, state->delta_count);
            allocate_device(&parallel_delta_ax, workspace->m);
            check_cusparse(cusparseCreateCsr(
                &parallel_delta_matrix, workspace->m, state->delta_count,
                state->delta_nnz, state->delta_A.rowPtr,
                state->delta_A.colIndex, state->delta_A.value,
                CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
                "create parallel delta profile A");
            check_cusparse(cusparseCreateDnVec(
                &parallel_delta_input_descr, state->delta_count,
                parallel_delta_input, CUDA_R_64F),
                "create parallel delta profile input");
            check_cusparse(cusparseCreateDnVec(
                &parallel_delta_ax_descr, workspace->m,
                parallel_delta_ax, CUDA_R_64F),
                "create parallel delta profile Ax");
            check_cusparse(hprlp_prepare_spmvop(
                sieved_handle, parallel_delta_matrix,
                parallel_delta_input_descr, parallel_delta_ax_descr,
                parallel_delta_ax_descr, CUDA_R_64F,
                &parallel_delta_operation),
                "prepare parallel delta profile A SpMVOp");
        }

        HPRLP_FLOAT *const candidate_scaled_y =
            state->use_packed_dictionary_x ? workspace->unit_scaled_y
                                           : nullptr;
        auto enqueue_candidate_nonempty_y = [&]() {
            check_cusparse(hprlp_run_spmvop(
                sieved_handle, sieved_operation, &sieved_alpha,
                &sieved_beta, sieved_x_hat, sieved_ax, sieved_ax),
                "run nonempty profile A SpMVOp");
            if (workspace->m > 0) {
                update_sieved_full_order_y_from_sieved_ax_kernel<<<
                    HPRLP_NUM_BLOCKS(workspace->m), kSievedVectorThreads, 0,
                    workspace->stream>>>(
                    workspace->y, workspace->AL, workspace->AU,
                    workspace->y_bound_type, workspace->last_y,
                    nonempty_ax, original_to_nonempty,
                    state->row_fixed_shift, candidate_scaled_y,
                    workspace->inverse_row_norm,
                    use_delta ? candidate_delta_input : nullptr,
                    use_delta ? state->delta_x_hat : nullptr,
                    candidate_delta_fixed,
                    use_delta ? state->delta_A.rowPtr : nullptr,
                    use_delta ? state->delta_A.colIndex : nullptr,
                    use_delta ? state->delta_A.value : nullptr,
                    nullptr,
                    candidate_delta_nonempty_words,
                    use_delta, workspace->m,
                    workspace->Halpern_params,
                    workspace->halpern_factors);
            }
        };
        auto enqueue_candidate_parallel_delta_y = [&]() {
            check_cusparse(hprlp_run_spmvop(
                sieved_handle, sieved_operation, &sieved_alpha,
                &sieved_beta, sieved_x_hat, sieved_ax, sieved_ax),
                "run parallel-delta profile base A SpMVOp");
            build_unscaled_delta_input_kernel<<<
                HPRLP_NUM_BLOCKS(state->delta_count), kSievedVectorThreads, 0,
                workspace->stream>>>(
                parallel_delta_input, state->delta_x_hat,
                state->delta_old_mask, state->delta_lower,
                state->delta_upper, state->delta_count);
            check_cusparse(hprlp_run_spmvop(
                sieved_handle, parallel_delta_operation, &sieved_alpha,
                &sieved_beta, parallel_delta_input_descr,
                parallel_delta_ax_descr, parallel_delta_ax_descr),
                "run parallel-delta profile delta A SpMVOp");
            if (workspace->m > 0) {
                update_sieved_full_order_y_from_sieved_ax_kernel<<<
                    HPRLP_NUM_BLOCKS(workspace->m), kSievedVectorThreads, 0,
                    workspace->stream>>>(
                    workspace->y, workspace->AL, workspace->AU,
                    workspace->y_bound_type, workspace->last_y,
                    nonempty_ax, original_to_nonempty,
                    state->row_fixed_shift, candidate_scaled_y,
                    workspace->inverse_row_norm, nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr,
                    parallel_delta_ax, candidate_delta_nonempty_words,
                    true, workspace->m,
                    workspace->Halpern_params,
                    workspace->halpern_factors);
            }
        };
        y_nonempty_cusparse_spmv_ms = time_repeated([&]() {
            check_cusparse(hprlp_run_spmvop(
                sieved_handle, sieved_operation, &sieved_alpha,
                &sieved_beta, sieved_x_hat, sieved_ax, sieved_ax),
                "time nonempty profile A SpMVOp");
        });
        y_nonempty_cusparse_update_ms = time_repeated([&]() {
            if (workspace->m <= 0) return;
            update_sieved_full_order_y_from_sieved_ax_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->m), kSievedVectorThreads, 0,
                workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU,
                workspace->y_bound_type, workspace->last_y,
                nonempty_ax, original_to_nonempty,
                state->row_fixed_shift, candidate_scaled_y,
                workspace->inverse_row_norm,
                use_delta ? candidate_delta_input : nullptr,
                use_delta ? state->delta_x_hat : nullptr,
                candidate_delta_fixed,
                use_delta ? state->delta_A.rowPtr : nullptr,
                use_delta ? state->delta_A.colIndex : nullptr,
                use_delta ? state->delta_A.value : nullptr,
                nullptr, candidate_delta_nonempty_words,
                use_delta, workspace->m,
                workspace->Halpern_params,
                workspace->halpern_factors);
        });
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        cudaGraph_t candidate_graph = nullptr;
        cudaGraphExec_t candidate_graph_exec = nullptr;
        HPRLP_FLOAT *const saved_delta_fixed = state->delta_fixed;
        HPRLP_FLOAT *const saved_delta_input = state->delta_input;
        if (use_delta) {
            state->delta_fixed = candidate_delta_fixed;
            state->delta_input = candidate_delta_input;
        }
        CUDA_CHECK(cudaStreamBeginCapture(
            workspace->stream, cudaStreamCaptureModeGlobal));
        HPRLP_FLOAT *const canonical_halpern_factors =
            workspace->halpern_factors;
        prepare_halpern_factor_batch_kernel<<<1, 1, 0, workspace->stream>>>(
            workspace->halpern_inner, canonical_halpern_factors,
            workspace->halpern_factor_batch,
            HPRLP_NORMAL_GRAPH_BATCH_SIZE);
        for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
            workspace->halpern_factors =
                workspace->halpern_factor_batch + 2 * i;
            enqueue_sieved_x_updates(workspace, state, use_delta);
            enqueue_candidate_nonempty_y();
        }
        workspace->halpern_factors = canonical_halpern_factors;
        CUDA_CHECK(cudaStreamEndCapture(
            workspace->stream, &candidate_graph));
        CUDA_CHECK(cudaGraphInstantiate(
            &candidate_graph_exec, candidate_graph, nullptr, nullptr, 0));

        cudaGraph_t parallel_delta_graph = nullptr;
        cudaGraphExec_t parallel_delta_graph_exec = nullptr;
        if (use_delta) {
            state->delta_input = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(
                workspace->stream, cudaStreamCaptureModeGlobal));
            prepare_halpern_factor_batch_kernel<<<
                1, 1, 0, workspace->stream>>>(
                workspace->halpern_inner, canonical_halpern_factors,
                workspace->halpern_factor_batch,
                HPRLP_NORMAL_GRAPH_BATCH_SIZE);
            for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
                workspace->halpern_factors =
                    workspace->halpern_factor_batch + 2 * i;
                enqueue_sieved_x_updates(workspace, state, true);
                enqueue_candidate_parallel_delta_y();
            }
            workspace->halpern_factors = canonical_halpern_factors;
            CUDA_CHECK(cudaStreamEndCapture(
                workspace->stream, &parallel_delta_graph));
            CUDA_CHECK(cudaGraphInstantiate(
                &parallel_delta_graph_exec, parallel_delta_graph,
                nullptr, nullptr, 0));
        }
        state->delta_fixed = saved_delta_fixed;
        state->delta_input = saved_delta_input;
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        y_nonempty_cusparse_build_ms =
            std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - candidate_build_started)
                .count();

        HPRLP_FLOAT *production_x = nullptr;
        HPRLP_FLOAT *production_x_hat = nullptr;
        HPRLP_FLOAT *production_y = nullptr;
        HPRLP_FLOAT *production_scaled_y = nullptr;
        allocate_device(&production_x, state->base_count);
        allocate_device(&production_x_hat, state->base_count);
        allocate_device(&production_y, workspace->m);
        if (candidate_scaled_y != nullptr) {
            allocate_device(&production_scaled_y, workspace->m);
        }
        int production_halpern_inner = 0;
        HPRLP_FLOAT production_halpern_factors[2] = {};

        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        CUDA_CHECK(cudaGraphLaunch(
            state->graph_exec_batch, workspace->stream));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            production_x, state->x,
            static_cast<std::size_t>(state->base_count) *
                sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            production_x_hat, state->x_hat,
            static_cast<std::size_t>(state->base_count) *
                sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            production_y, workspace->y,
            static_cast<std::size_t>(workspace->m) * sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
        if (candidate_scaled_y != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(
                production_scaled_y, workspace->unit_scaled_y,
                static_cast<std::size_t>(workspace->m) *
                    sizeof(HPRLP_FLOAT),
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        CUDA_CHECK(cudaMemcpy(
            &production_halpern_inner, workspace->halpern_inner,
            sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            production_halpern_factors, workspace->halpern_factors,
            sizeof(production_halpern_factors), cudaMemcpyDeviceToHost));

        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        CUDA_CHECK(cudaGraphLaunch(candidate_graph_exec, workspace->stream));
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        HPRLP_FLOAT max_abs_diff = 0.0;
        HPRLP_FLOAT max_relative_diff = 0.0;
        auto compare_float_vector = [&](const HPRLP_FLOAT *reference,
                                        const HPRLP_FLOAT *candidate,
                                        std::size_t count,
                                        long long *mismatches) {
            const HPRLP_device_vector_compare_result result =
                compare_vectors_gpu(
                    reference, candidate, count, workspace->stream);
            *mismatches = static_cast<long long>(result.mismatch_count);
            max_abs_diff = std::max(
                max_abs_diff,
                hprlp_nonnegative_double_from_bits(result.max_abs_bits));
            max_relative_diff = std::max(
                max_relative_diff,
                hprlp_nonnegative_double_from_bits(
                    result.max_relative_bits));
        };
        compare_float_vector(
            production_x, state->x,
            static_cast<std::size_t>(state->base_count),
            &y_nonempty_cusparse_x_mismatches);
        compare_float_vector(
            production_x_hat, state->x_hat,
            static_cast<std::size_t>(state->base_count),
            &y_nonempty_cusparse_x_hat_mismatches);
        compare_float_vector(
            production_y, workspace->y,
            static_cast<std::size_t>(workspace->m),
            &y_nonempty_cusparse_y_mismatches);
        if (candidate_scaled_y != nullptr) {
            compare_float_vector(
                production_scaled_y, workspace->unit_scaled_y,
                static_cast<std::size_t>(workspace->m),
                &y_nonempty_cusparse_scaled_y_mismatches);
        } else {
            y_nonempty_cusparse_scaled_y_mismatches = 0;
        }
        int candidate_halpern_inner = 0;
        HPRLP_FLOAT candidate_halpern_factors[2] = {};
        CUDA_CHECK(cudaMemcpy(
            &candidate_halpern_inner, workspace->halpern_inner,
            sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(
            candidate_halpern_factors, workspace->halpern_factors,
            sizeof(candidate_halpern_factors), cudaMemcpyDeviceToHost));
        y_nonempty_cusparse_halpern_mismatches =
            (production_halpern_inner != candidate_halpern_inner ? 1 : 0) +
            (production_halpern_factors[0] !=
                     candidate_halpern_factors[0]
                 ? 1
                 : 0) +
            (production_halpern_factors[1] !=
                     candidate_halpern_factors[1]
                 ? 1
                 : 0);
        y_nonempty_cusparse_max_abs_diff = max_abs_diff;
        y_nonempty_cusparse_max_relative_diff = max_relative_diff;

        if (use_delta) {
            restore_mutable_state();
            refresh_sieved_factor_scaled_y(workspace, state);
            refresh_sieved_factor_scaled_x_hat(workspace, state);
            CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
            CUDA_CHECK(cudaGraphLaunch(
                parallel_delta_graph_exec, workspace->stream));
            CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

            max_abs_diff = 0.0;
            max_relative_diff = 0.0;
            long long mismatch_count = 0;
            long long total_mismatches = 0;
            compare_float_vector(
                production_x, state->x,
                static_cast<std::size_t>(state->base_count),
                &mismatch_count);
            total_mismatches += mismatch_count;
            compare_float_vector(
                production_x_hat, state->x_hat,
                static_cast<std::size_t>(state->base_count),
                &mismatch_count);
            total_mismatches += mismatch_count;
            compare_float_vector(
                production_y, workspace->y,
                static_cast<std::size_t>(workspace->m),
                &mismatch_count);
            total_mismatches += mismatch_count;
            if (candidate_scaled_y != nullptr) {
                compare_float_vector(
                    production_scaled_y, workspace->unit_scaled_y,
                    static_cast<std::size_t>(workspace->m),
                    &mismatch_count);
                total_mismatches += mismatch_count;
            }
            CUDA_CHECK(cudaMemcpy(
                &candidate_halpern_inner, workspace->halpern_inner,
                sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(
                candidate_halpern_factors, workspace->halpern_factors,
                sizeof(candidate_halpern_factors),
                cudaMemcpyDeviceToHost));
            total_mismatches +=
                production_halpern_inner != candidate_halpern_inner ? 1 : 0;
            total_mismatches +=
                production_halpern_factors[0] !=
                    candidate_halpern_factors[0] ? 1 : 0;
            total_mismatches +=
                production_halpern_factors[1] !=
                    candidate_halpern_factors[1] ? 1 : 0;
            y_nonempty_cusparse_parallel_delta_mismatches =
                total_mismatches;
            y_nonempty_cusparse_parallel_delta_max_abs_diff =
                max_abs_diff;
            y_nonempty_cusparse_parallel_delta_max_relative_diff =
                max_relative_diff;
        }

        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        y_nonempty_cusparse_graph_batch_ms = time_repeated([&]() {
            CUDA_CHECK(cudaGraphLaunch(
                candidate_graph_exec, workspace->stream));
        }) / HPRLP_NORMAL_GRAPH_BATCH_SIZE;
        if (use_delta) {
            restore_mutable_state();
            refresh_sieved_factor_scaled_y(workspace, state);
            refresh_sieved_factor_scaled_x_hat(workspace, state);
            CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
            y_nonempty_cusparse_parallel_delta_graph_batch_ms =
                time_repeated([&]() {
                    CUDA_CHECK(cudaGraphLaunch(
                        parallel_delta_graph_exec, workspace->stream));
                }) / HPRLP_NORMAL_GRAPH_BATCH_SIZE;
        }
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        if (parallel_delta_graph_exec != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(parallel_delta_graph_exec));
            CUDA_CHECK(cudaGraphDestroy(parallel_delta_graph));
        }
        hprlp_destroy_spmvop(&parallel_delta_operation);
        if (parallel_delta_ax_descr != nullptr) {
            check_cusparse(cusparseDestroyDnVec(parallel_delta_ax_descr),
                           "destroy parallel delta profile Ax");
            check_cusparse(cusparseDestroyDnVec(
                parallel_delta_input_descr),
                "destroy parallel delta profile input");
            check_cusparse(cusparseDestroySpMat(parallel_delta_matrix),
                           "destroy parallel delta profile A");
        }
        CUDA_CHECK(cudaFree(parallel_delta_ax));
        CUDA_CHECK(cudaFree(parallel_delta_input));
        CUDA_CHECK(cudaGraphExecDestroy(candidate_graph_exec));
        CUDA_CHECK(cudaGraphDestroy(candidate_graph));
        hprlp_destroy_spmvop(&sieved_operation);
        check_cusparse(cusparseDestroyDnVec(sieved_ax),
                       "destroy nonempty profile Ax");
        check_cusparse(cusparseDestroyDnVec(sieved_x_hat),
                       "destroy nonempty profile xhat");
        check_cusparse(cusparseDestroySpMat(sieved_matrix),
                       "destroy nonempty profile A");
        check_cusparse(cusparseDestroy(sieved_handle),
                       "destroy nonempty profile handle");
        CUDA_CHECK(cudaFree(nonempty_ax));
        CUDA_CHECK(cudaFree(nonempty_row_ptr));
        CUDA_CHECK(cudaFree(original_to_nonempty));
        CUDA_CHECK(cudaFree(production_x));
        CUDA_CHECK(cudaFree(production_x_hat));
        CUDA_CHECK(cudaFree(production_y));
        CUDA_CHECK(cudaFree(production_scaled_y));
        CUDA_CHECK(cudaFree(candidate_delta_only_count_device));
        CUDA_CHECK(cudaFree(candidate_delta_only_rows));
        CUDA_CHECK(cudaFree(candidate_delta_nonempty_words));
        CUDA_CHECK(cudaFree(candidate_delta_fixed));
        CUDA_CHECK(cudaFree(candidate_delta_input));
    }

    if (!use_delta && state->use_dictionary_empty_row_batch) {
        int *const all_short_rows = state->A_rows_short;
        const int all_short_count = state->A_short_count;
        state->A_rows_short = state->signed_A_rows_short_nonempty;
        state->A_short_count = state->signed_A_short_nonempty_count;
        y_nonempty_only_ms = time_repeated([&]() {
            enqueue_sieved_y_updates(workspace, state, false);
        });
        state->A_rows_short = all_short_rows;
        state->A_short_count = all_short_count;
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        prepare_halpern_factor_batch_kernel<<<1, 1, 0, workspace->stream>>>(
            workspace->halpern_inner, workspace->halpern_factors,
            workspace->halpern_factor_batch, HPRLP_NORMAL_GRAPH_BATCH_SIZE);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        y_empty_batch_ms_per_iteration = time_repeated([&]() {
            enqueue_sieved_dictionary_empty_y_batch(workspace, state);
        }) / HPRLP_NORMAL_GRAPH_BATCH_SIZE;
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }

    if (use_delta && state->use_signed_factorized) {
        // Diagnostic-only comparisons use the same production enqueue
        // function. Mutable solver state is restored before execution
        // resumes, so neither comparison changes the numerical trajectory.
        y_base_only_ms = time_repeated([&]() {
            enqueue_sieved_y_updates(workspace, state, false);
        });
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

        const bool production_uses_combined =
            state->signed_y_uses_combined;
        const bool production_uses_scalar =
            state->signed_y_uses_scalar;
        state->signed_y_uses_combined = !production_uses_combined;
        state->signed_y_uses_scalar = false;
        y_alternate_ms = time_repeated([&]() {
            enqueue_sieved_y_updates(workspace, state, true);
        });
        state->signed_y_uses_combined = production_uses_combined;
        state->signed_y_uses_scalar = production_uses_scalar;
        restore_mutable_state();
        refresh_sieved_factor_scaled_y(workspace, state);
        refresh_sieved_factor_scaled_x_hat(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }

    halpern_ms = time_repeated([&]() {
        advance_halpern_factors(workspace);
    });
    restore_mutable_state();
    refresh_sieved_factor_scaled_y(workspace, state);
    refresh_sieved_factor_scaled_x_hat(workspace, state);
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(x_backup);
    cudaFree(x_hat_backup);
    cudaFree(delta_x_backup);
    cudaFree(delta_x_hat_backup);
    cudaFree(y_backup);
    cudaFree(halpern_inner_backup);
    cudaFree(halpern_factors_backup);

    std::cout << std::fixed << std::setprecision(6)
              << "  sieved profile: iteration=" << iteration
              << " repeats=" << repeats
              << " rows=" << workspace->m
              << " base_columns=" << state->base_count
              << " base_nnz=" << state->base_sieved_nnz
              << " delta_columns=" << state->delta_count
              << " delta_nnz=" << state->delta_nnz
              << " signed_y_scalar="
              << (state->signed_y_uses_scalar ? "yes" : "no")
              << " graph_ms=" << graph_ms
              << " graph_batch_ms_per_iteration=" << graph_batch_ms
              << " x_stage_ms=" << x_stage_ms
              << " y_stage_ms=" << y_stage_ms
              << " y_nonempty_only_ms=" << y_nonempty_only_ms
              << " y_empty_batch_ms_per_iteration="
              << y_empty_batch_ms_per_iteration
              << " y_base_only_ms=" << y_base_only_ms
              << " y_alternate_ms=" << y_alternate_ms
              << " y_cusparse_spmv_ms=" << y_cusparse_spmv_ms
              << " y_dense_add_shift_ms=" << y_dense_add_shift_ms
              << " y_dense_update_ms=" << y_dense_update_ms
              << " y_nonempty_cusparse_graph_batch_ms_per_iteration="
              << y_nonempty_cusparse_graph_batch_ms
              << " y_nonempty_cusparse_parallel_delta_graph_batch_ms_per_iteration="
              << y_nonempty_cusparse_parallel_delta_graph_batch_ms
              << " y_nonempty_cusparse_spmv_ms="
              << y_nonempty_cusparse_spmv_ms
              << " y_nonempty_cusparse_update_ms="
              << y_nonempty_cusparse_update_ms
              << " y_nonempty_cusparse_build_ms="
              << y_nonempty_cusparse_build_ms
              << " y_nonempty_cusparse_rows="
              << y_nonempty_cusparse_rows
              << " y_nonempty_cusparse_delta_only_rows="
              << y_nonempty_cusparse_delta_only_rows
              << " y_nonempty_cusparse_x_mismatches="
              << y_nonempty_cusparse_x_mismatches
              << " y_nonempty_cusparse_x_hat_mismatches="
              << y_nonempty_cusparse_x_hat_mismatches
              << " y_nonempty_cusparse_y_mismatches="
              << y_nonempty_cusparse_y_mismatches
              << " y_nonempty_cusparse_scaled_y_mismatches="
              << y_nonempty_cusparse_scaled_y_mismatches
              << " y_nonempty_cusparse_halpern_mismatches="
              << y_nonempty_cusparse_halpern_mismatches
              << " y_nonempty_cusparse_max_abs_diff="
              << y_nonempty_cusparse_max_abs_diff
              << " y_nonempty_cusparse_parallel_delta_mismatches="
              << y_nonempty_cusparse_parallel_delta_mismatches
              << " y_nonempty_cusparse_parallel_delta_max_abs_diff="
              << y_nonempty_cusparse_parallel_delta_max_abs_diff
              << " y_nonempty_cusparse_parallel_delta_max_relative_diff="
              << y_nonempty_cusparse_parallel_delta_max_relative_diff
              << " y_production_variant="
              << (state->signed_y_uses_combined ? "combined" : "bucketed")
              << " A_short_rows=" << state->A_short_count
              << " A_short_nonempty_rows="
              << state->signed_A_short_nonempty_count
              << " A_empty_rows=" << state->signed_A_empty_count
              << " A_delta_only_rows=" << state->signed_delta_only_count
              << " A_medium_rows=" << state->signed_A_medium_count
              << " A_long_rows=" << state->signed_A_long_count
              << " halpern_ms=" << halpern_ms
              << std::defaultfloat << std::endl;
    if (y_nonempty_cusparse_max_abs_diff >= 0.0) {
        std::cout << std::scientific << std::setprecision(17)
                  << "  sieved nonempty cusparse comparison: max_abs_diff="
                  << y_nonempty_cusparse_max_abs_diff
                  << " max_relative_diff="
                  << y_nonempty_cusparse_max_relative_diff
                  << std::defaultfloat << std::endl;
    }
    if (y_nonempty_cusparse_parallel_delta_max_abs_diff >= 0.0) {
        std::cout << std::scientific << std::setprecision(17)
                  << "  sieved parallel delta comparison: max_abs_diff="
                  << y_nonempty_cusparse_parallel_delta_max_abs_diff
                  << " max_relative_diff="
                  << y_nonempty_cusparse_parallel_delta_max_relative_diff
                  << std::defaultfloat << std::endl;
    }
}
