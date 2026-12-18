// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Retained pre-Note row engine: mask, builds, launches and graphs.

bool refresh_sieved_row_mask(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (!sieved_rows_enabled() || workspace->m <= 0) return false;
    CUDA_CHECK(cudaMemsetAsync(
        state->row_changed_device, 0, sizeof(int), workspace->stream));
    if (state->row_mask_started) {
        update_y_bar_mask_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->y_bar_mask, workspace->y_bar,
            state->row_changed_device,
            state->row_active_count_by_warp_device, workspace->m);
    } else {
        initialize_y_bar_mask_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->y_bar_mask, workspace->y_bar, workspace->AL,
            workspace->AU, workspace->y_bound_type,
            state->row_changed_device,
            state->row_active_count_by_warp_device, workspace->m);
        state->row_mask_started = true;
    }
    CUDA_CHECK(cub::DeviceReduce::Sum(
        state->row_count_reduce_temp,
        state->row_count_reduce_temp_bytes,
        state->row_active_count_by_warp_device,
        state->row_active_count_device,
        state->row_active_count_warp_count, workspace->stream));
    int changed = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &changed, state->row_changed_device, sizeof(int),
        cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaMemcpyAsync(
        &state->row_active_count, state->row_active_count_device,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->row_mask_changed = changed != 0;
    return state->row_mask_changed;
}

void build_device_medium_long_buckets(
    const int *row_ptr,
    int row_count,
    int medium_count,
    int long_count,
    int **row_buckets,
    int **medium_rows,
    int **long_rows,
    int *scratch_counts,
    cudaStream_t stream);

void enqueue_sieved_row_iteration_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state);

void profile_sieved_row_backend_candidates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters,
    int iteration);

void prepare_sieved_row_spmv_pair(
    HPRLP_workspace_gpu *workspace,
    sparseMatrix &row_A,
    sparseMatrix &row_AT,
    HPRLP_FLOAT *row_Ax,
    HPRLP_FLOAT *row_y,
    int row_y_count,
    int active_count,
    HPRLP_FLOAT at_beta,
    bool prepare_a,
    bool prepare_at,
    CUSPARSE_spmvop_A *a_pointer,
    CUSPARSE_spmvop_AT *at_pointer) {
    if (!prepare_a && !prepare_at) return;
    CUSPARSE_spmvop_A &a = *a_pointer;
    CUSPARSE_spmvop_AT &at = *at_pointer;
    check_cusparse(cusparseCreate(&a.cusparseHandle),
                   "cusparseCreate sieved rows");
    at.cusparseHandle = a.cusparseHandle;
    check_cusparse(cusparseSetStream(a.cusparseHandle, workspace->stream),
                   "cusparseSetStream sieved rows");
    a.alpha = at.alpha = 1.0;
    a.beta = 0.0;
    at.beta = at_beta;
    a.computeType = at.computeType = CUDA_R_64F;

    if (prepare_a) {
        check_cusparse(cusparseCreateDnVec(
            &a.x_hat_cusparseDescr, workspace->n, workspace->x_hat,
            CUDA_R_64F), "create row-sieved xhat");
        check_cusparse(cusparseCreateDnVec(
            &a.Ax_cusparseDescr, active_count, row_Ax,
            CUDA_R_64F), "create row-sieved Ax");
        check_cusparse(cusparseCreateCsr(
            &a.A_cusparseDescr, row_A.row, row_A.col,
            row_A.numElements, hprlp_sparse_row_offsets(&row_A),
            hprlp_sparse_column_indices(&row_A), row_A.value,
            hprlp_sparse_has_64bit_offsets(&row_A)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            hprlp_sparse_has_64bit_column_indices(&row_A)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
            "create row-sieved A");
        check_cusparse(hprlp_prepare_spmvop(
            a.cusparseHandle, a.A_cusparseDescr, a.x_hat_cusparseDescr,
            a.Ax_cusparseDescr, a.Ax_cusparseDescr, a.computeType,
            &a.operation), "prepare row-sieved A SpMVOp");
    }

    if (prepare_at) {
        check_cusparse(cusparseCreateDnVec(
            &at.y_cusparseDescr, row_y_count, row_y, CUDA_R_64F),
            "create row-sieved y");
        check_cusparse(cusparseCreateDnVec(
            &at.ATy_cusparseDescr, workspace->n, workspace->ATy,
            CUDA_R_64F), "create row-sieved ATy");
        check_cusparse(cusparseCreateCsr(
            &at.AT_cusparseDescr, row_AT.row, row_AT.col,
            row_AT.numElements, hprlp_sparse_row_offsets(&row_AT),
            hprlp_sparse_column_indices(&row_AT), row_AT.value,
            hprlp_sparse_has_64bit_offsets(&row_AT)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            hprlp_sparse_has_64bit_column_indices(&row_AT)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
            "create row-sieved AT");
        check_cusparse(hprlp_prepare_spmvop(
            at.cusparseHandle, at.AT_cusparseDescr,
            at.y_cusparseDescr, at.ATy_cusparseDescr,
            at.ATy_cusparseDescr, at.computeType, &at.operation),
            "prepare row-sieved AT SpMVOp");
    }
}

void prepare_sieved_row_spmv(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool prepare_all_candidates) {
    prepare_sieved_row_spmv_pair(
        workspace, state->row_A, state->row_AT, state->row_Ax,
        state->use_sieved_row_y ? state->row_y : workspace->y,
        state->use_sieved_row_y ? state->row_base_count : workspace->m,
        state->row_base_count, 0.0,
        prepare_all_candidates ||
            (!state->row_use_fused_y && !state->row_use_signed_y &&
             !state->row_use_packed_dictionary_y),
        prepare_all_candidates ||
            (!state->row_use_fused_x && !state->row_use_signed_x &&
             !state->row_use_packed_dictionary_x),
        &state->row_spmv_A, &state->row_spmv_AT);
}

bool build_sieved_row_workspace_from_wide_source(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters, int iteration,
    std::chrono::steady_clock::time_point started);

bool build_sieved_row_workspace(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters,
    int iteration) {
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    const auto start = std::chrono::steady_clock::now();
    state->row_base_count = state->row_active_count;
    state->row_delta_work_accum = 0;
    if (workspace->m > 0) {
        std::size_t scan_temp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr, scan_temp_bytes,
            state->row_active_count_by_warp_device,
            state->row_active_count_by_warp_device,
            state->row_active_count_warp_count, workspace->stream));
        ensure_device_byte_capacity(
            &state->construction_temp, &state->construction_temp_capacity,
            scan_temp_bytes);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            state->construction_temp, scan_temp_bytes,
            state->row_active_count_by_warp_device,
            state->row_active_count_by_warp_device,
            state->row_active_count_warp_count, workspace->stream));
    }
    allocate_device(
        &state->row_active_to_original, state->row_active_count);
    if (workspace->m > 0) {
        scatter_active_row_indices_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->y_bar_mask, state->row_active_count_by_warp_device,
            state->row_active_to_original, workspace->m);
    }

    if (hprlp_sparse_has_64bit_offsets(workspace->A)) {
        return build_sieved_row_workspace_from_wide_source(
            workspace, state, parameters, iteration, start);
    }
    state->row_A.row = state->row_active_count;
    state->row_A.col = workspace->n;
    allocate_device(
        &state->row_A.rowPtr,
        static_cast<std::size_t>(state->row_active_count) + 1);
    CUDA_CHECK(cudaMemsetAsync(
        state->row_A.rowPtr, 0, sizeof(int), workspace->stream));
    if (state->row_active_count > 0) {
        selected_csr_row_lengths_kernel<<<
            HPRLP_NUM_BLOCKS(state->row_active_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->row_A.rowPtr, state->row_active_to_original,
            workspace->A->rowPtr, state->row_active_count);
        std::size_t scan_temp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, scan_temp_bytes, state->row_A.rowPtr + 1,
            state->row_A.rowPtr + 1, state->row_active_count,
            workspace->stream));
        ensure_device_byte_capacity(
            &state->construction_temp, &state->construction_temp_capacity,
            scan_temp_bytes);
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            state->construction_temp, scan_temp_bytes,
            state->row_A.rowPtr + 1, state->row_A.rowPtr + 1,
            state->row_active_count, workspace->stream));
    }
    int sieved_nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &sieved_nnz, state->row_A.rowPtr + state->row_active_count,
        sizeof(int), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->row_A.numElements = sieved_nnz;
    const HPRLP_FLOAT retained_nnz_ratio = workspace->A->numElements > 0
        ? static_cast<HPRLP_FLOAT>(sieved_nnz) /
            workspace->A->numElements
        : 1.0;
    const auto packed_indices_fit = [](int index_count,
                                       unsigned code_bits) {
        if (index_count < 0 || code_bits >= 32) return false;
        const unsigned index_bits = 32 - code_bits;
        const std::uint64_t capacity = UINT64_C(1) << index_bits;
        return static_cast<std::uint64_t>(index_count) <= capacity;
    };
    state->row_use_signed_x =
        workspace->x_backend == HPRLPXBackend::SignedUnitPacked &&
        workspace->signed_unit_operator_ready &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_x_hat != nullptr;
    state->row_use_signed_y =
        (workspace->y_backend == HPRLPYBackend::SignedUnitPacked ||
         workspace->y_backend ==
             HPRLPYBackend::SignedUnitPackedCombined) &&
        workspace->signed_unit_operator_ready &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_x_hat != nullptr;
    state->row_signed_y_uses_combined = state->row_use_signed_y &&
        workspace->y_backend == HPRLPYBackend::SignedUnitPackedCombined;
    const bool selected_dictionary_x =
        workspace->x_backend == HPRLPXBackend::PackedDictionary ||
        workspace->x_backend ==
            HPRLPXBackend::FixedDegreePackedDictionary;
    state->row_use_packed_dictionary_x = selected_dictionary_x &&
        workspace->dictionary_operator_x_ready &&
        workspace->packed_dictionary_storage ==
            HPRLPPackedDictionaryStorage::PackedU32 &&
        workspace->coefficient_dictionary != nullptr &&
        workspace->AT_dictionary_packed_u32 != nullptr &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_x_hat != nullptr &&
        packed_indices_fit(
            state->row_active_count,
            workspace->packed_dictionary_code_bits);
    state->row_use_packed_dictionary_y =
        workspace->y_backend == HPRLPYBackend::PackedDictionary &&
        workspace->dictionary_operator_y_ready &&
        workspace->A_packed_dictionary_storage ==
            HPRLPPackedDictionaryStorage::PackedU32 &&
        workspace->A_coefficient_dictionary != nullptr &&
        workspace->A_dictionary_packed_u32 != nullptr &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_x_hat != nullptr &&
        packed_indices_fit(
            workspace->n,
            workspace->A_packed_dictionary_code_bits);
    if (state->row_backend_profile_done) {
        state->row_use_fused_x = state->row_selected_use_fused_x;
        state->row_use_fused_y = state->row_selected_use_fused_y;
        state->row_use_signed_x = state->row_selected_use_signed_x;
        state->row_use_signed_y = state->row_selected_use_signed_y;
        state->row_use_packed_dictionary_x =
            state->row_selected_use_packed_dictionary_x;
        state->row_use_packed_dictionary_y =
            state->row_selected_use_packed_dictionary_y;
    }
    const bool row_has_special_x = state->row_use_signed_x ||
        state->row_use_packed_dictionary_x;
    const bool row_has_special_y = state->row_use_signed_y ||
        state->row_use_packed_dictionary_y;
    const bool profile_row_backends =
        (sieved_row_compressed_autotune_enabled() ||
         sieved_row_backend_profile_enabled()) &&
        !state->row_backend_profile_done;
    state->use_sieved_row_y =
        row_has_special_x || row_has_special_y ||
        retained_nnz_ratio <= sieved_row_y_nnz_ratio();
    allocate_device(&state->row_A.colIndex, sieved_nnz);
    allocate_device(&state->row_A.value, sieved_nnz);
    if (state->row_active_count > 0 && sieved_nnz > 0) {
        copy_selected_csr_rows_kernel<<<
            state->row_active_count, 256, 0, workspace->stream>>>(
            state->row_A.colIndex, state->row_A.value,
            state->row_A.rowPtr, state->row_active_to_original,
            workspace->A->rowPtr, workspace->A->colIndex,
            workspace->A->value, state->row_active_count);
    }
    transpose_csr(
        state->row_A, &state->row_AT, workspace->stream,
        state->transpose_handle, &state->construction_temp,
        &state->construction_temp_capacity);
    if (!state->use_sieved_row_y) {
        if (sieved_nnz > 0) {
            remap_sieved_row_columns_kernel<<<
                HPRLP_NUM_BLOCKS(sieved_nnz), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_AT.colIndex, state->row_active_to_original,
                sieved_nnz);
        }
        state->row_AT.col = workspace->m;
    }
    if (!state->row_backend_profile_done) {
        state->row_use_fused_x =
            !row_has_special_x && workspace->sieved_use_fused_x;
        state->row_use_fused_y =
            !row_has_special_y && workspace->sieved_use_fused_y;
    }
    CUDA_CHECK(cudaMemsetAsync(
        state->base_row_analysis_device, 0,
        2 * kSievedRowAnalysisFields * sizeof(int), workspace->stream));
    if (state->row_use_fused_x || row_has_special_x ||
        profile_row_backends) {
        allocate_device(&state->row_AT_row_buckets, workspace->n);
        if (workspace->n > 0) {
            analyze_sieved_rows_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_AT.rowPtr, state->row_AT_row_buckets,
                state->base_row_analysis_device, workspace->n);
        }
    }
    if (state->row_use_fused_y || row_has_special_y ||
        profile_row_backends) {
        allocate_device(
            &state->row_A_row_buckets, state->row_base_count);
        if (state->row_base_count > 0) {
            analyze_sieved_rows_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_A.rowPtr, state->row_A_row_buckets,
                state->base_row_analysis_device + kSievedRowAnalysisFields,
                state->row_base_count);
        }
    }
    int row_analysis[2 * kSievedRowAnalysisFields] = {};
    CUDA_CHECK(cudaMemcpyAsync(
        row_analysis, state->base_row_analysis_device,
        sizeof(row_analysis), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->row_AT_short_count = row_analysis[kSievedRowShortCount];
    state->row_AT_warp_count = row_analysis[kSievedRowWarpCount];
    state->row_AT_rows_short = state->row_AT_short_count > 0
        ? state->row_AT_row_buckets : nullptr;
    state->row_AT_rows_warp = state->row_AT_warp_count > 0
        ? state->row_AT_row_buckets + workspace->n -
            state->row_AT_warp_count
        : nullptr;
    const int *const a_analysis =
        row_analysis + kSievedRowAnalysisFields;
    state->row_A_short_count = a_analysis[kSievedRowShortCount];
    state->row_A_warp_count = a_analysis[kSievedRowWarpCount];
    state->row_A_rows_short = state->row_A_short_count > 0
        ? state->row_A_row_buckets : nullptr;
    state->row_A_rows_warp = state->row_A_warp_count > 0
        ? state->row_A_row_buckets + state->row_base_count -
            state->row_A_warp_count
        : nullptr;
    if (row_has_special_x) {
        state->row_AT_medium_count =
            row_analysis[kSievedRowMediumCount];
        state->row_AT_long_count =
            row_analysis[kSievedRowLongCount];
        build_device_medium_long_buckets(
            state->row_AT.rowPtr, workspace->n,
            state->row_AT_medium_count, state->row_AT_long_count,
            &state->row_AT_special_row_buckets,
            &state->row_AT_rows_medium, &state->row_AT_rows_long,
            state->base_row_analysis_device, workspace->stream);
    }
    if (row_has_special_y) {
        state->row_A_medium_count =
            a_analysis[kSievedRowMediumCount];
        state->row_A_long_count =
            a_analysis[kSievedRowLongCount];
        build_device_medium_long_buckets(
            state->row_A.rowPtr, state->row_base_count,
            state->row_A_medium_count, state->row_A_long_count,
            &state->row_A_special_row_buckets,
            &state->row_A_rows_medium, &state->row_A_rows_long,
            state->base_row_analysis_device, workspace->stream);
        state->row_signed_y_uses_scalar = state->row_use_signed_y &&
            hprlp_all_rows_fit_scalar(
                state->row_base_count,
                a_analysis[kSievedRowMaxNnz],
                HPRLP_UNIT_SCALAR_ROW_MAX_NNZ) &&
            !state->row_signed_y_uses_combined;
    }
    if (profile_row_backends ||
        (!state->row_use_fused_y && !row_has_special_y)) {
        allocate_device(&state->row_Ax, state->row_active_count);
    }
    if (state->use_sieved_row_y) {
        allocate_device(&state->row_y, state->row_active_count);
        allocate_device(&state->row_last_y, state->row_active_count);
        allocate_device(&state->row_lower, state->row_active_count);
        allocate_device(&state->row_upper, state->row_active_count);
        gather_sieved_row_state_kernel<<<
            HPRLP_NUM_BLOCKS(state->row_active_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->row_y, state->row_last_y, state->row_lower,
            state->row_upper, workspace->y, workspace->last_y,
            workspace->AL, workspace->AU,
            state->row_active_to_original, state->row_active_count);
    }
    if (row_has_special_x || row_has_special_y) {
        allocate_device(
            &state->row_inverse_row_norm, state->row_active_count);
        if (row_has_special_x || state->row_use_signed_y) {
            allocate_device(&state->row_scaled_y, state->row_active_count);
        }
        if (row_has_special_y) {
            allocate_device(&state->row_bound_type, state->row_active_count);
        }
        if (state->row_active_count > 0) {
            gather_sieved_row_backend_state_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_active_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_inverse_row_norm, state->row_scaled_y,
                state->row_bound_type, workspace->inverse_row_norm,
                workspace->y, workspace->y_bound_type,
                state->row_active_to_original, state->row_active_count);
        }
    }
    if (state->row_use_signed_x) {
        allocate_device(
            &state->row_AT_packed_entries_u32,
            state->row_AT.numElements);
        if (state->row_AT.numElements > 0) {
            pack_signed_entries_u32_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_AT.numElements), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_AT_packed_entries_u32,
                state->row_AT.colIndex, state->row_AT.value,
                state->row_AT.numElements);
        }
    } else if (state->row_use_packed_dictionary_x) {
        allocate_device(
            &state->row_AT_packed_entries_u32,
            state->row_AT.numElements);
        allocate_device(&state->row_original_to_active, workspace->m);
        CUDA_CHECK(cudaMemsetAsync(
            state->row_original_to_active, 0xff,
            static_cast<std::size_t>(workspace->m) * sizeof(int),
            workspace->stream));
        if (state->row_active_count > 0) {
            scatter_original_to_selected_rows_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_active_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_original_to_active,
                state->row_active_to_original,
                state->row_active_count);
        }
        if (workspace->n > 0 && state->row_AT.numElements > 0) {
            filter_packed_dictionary_AT_rows_kernel<<<
                workspace->n, 32, 0, workspace->stream>>>(
                state->row_AT_packed_entries_u32,
                state->row_AT.rowPtr, workspace->AT->rowPtr,
                workspace->AT_dictionary_packed_u32,
                state->row_original_to_active,
                workspace->packed_dictionary_code_bits, workspace->n);
        }
    }
    if (state->row_use_signed_y) {
        allocate_device(
            &state->row_A_packed_entries_u32,
            state->row_A.numElements);
        if (state->row_A.numElements > 0) {
            pack_signed_entries_u32_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_A.numElements), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_A_packed_entries_u32,
                state->row_A.colIndex, state->row_A.value,
                state->row_A.numElements);
        }
    } else if (state->row_use_packed_dictionary_y) {
        allocate_device(
            &state->row_A_packed_entries_u32,
            state->row_A.numElements);
        if (state->row_base_count > 0 && state->row_A.numElements > 0) {
            copy_selected_packed_dictionary_rows_kernel<<<
                state->row_base_count, 256, 0, workspace->stream>>>(
                state->row_A_packed_entries_u32,
                state->row_A.rowPtr, state->row_active_to_original,
                workspace->A->rowPtr,
                workspace->A_dictionary_packed_u32,
                state->row_base_count);
        }
    }
    zero_inactive_y_state_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        workspace->y, workspace->last_y, state->y_bar_mask, workspace->m);
    const auto row_backend_profile_started =
        std::chrono::steady_clock::now();
    prepare_sieved_row_spmv(workspace, state, profile_row_backends);
    if (profile_row_backends) {
        profile_sieved_row_backend_candidates(
            workspace, state, parameters, iteration);
        // Do not let autotune calls share cuSPARSE descriptor/preprocess
        // state with production iterations.  Recreate only the descriptors
        // selected for production after tuning.
        destroy_spmv(&state->row_spmv_A, &state->row_spmv_AT);
        prepare_sieved_row_spmv(workspace, state, false);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        const double isolated_total_ms =
            1000.0 * std::chrono::duration<double>(
                std::chrono::steady_clock::now() -
                row_backend_profile_started).count();
        std::cout << "  row backend autotune isolated_total_ms="
                  << std::fixed << std::setprecision(3)
                  << isolated_total_ms
                  << " (includes candidate descriptors and production "
                     "descriptor rebuild)"
                  << std::defaultfloat << std::setprecision(2)
                  << std::endl;
    }
    CUDA_CHECK(cudaMemcpyAsync(
        state->row_base_mask, state->y_bar_mask,
        static_cast<std::size_t>(workspace->m) * sizeof(std::uint8_t),
        cudaMemcpyDeviceToDevice, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->row_built = true;
    state->row_rebuilds += 1;
    state->row_last_rebuild_iteration = iteration;
    state->row_build_time += std::chrono::duration<HPRLP_FLOAT>(
        std::chrono::steady_clock::now() - start).count();
    if (std::getenv("HPRLP_TRACE_ROW_SIEVING") != nullptr) {
        std::cout << "  row-sieved build: iteration=" << iteration
                  << ", active_rows=" << state->row_active_count
                  << "/" << workspace->m << ", nnz=" << sieved_nnz
                  << "/" << workspace->A->numElements
                  << ", storage="
                  << (state->use_sieved_row_y ? "sieved" : "full")
                  << ", x_backend="
                  << (state->row_use_packed_dictionary_x
                      ? "packed-dictionary"
                      : (state->row_use_signed_x ? "signed-packed"
                         : (state->row_use_fused_x
                            ? "fused" : "cusparse")))
                  << ", y_backend="
                  << (state->row_use_packed_dictionary_y
                      ? "packed-dictionary"
                      : (state->row_use_signed_y
                         ? (state->row_signed_y_uses_combined
                            ? "signed-packed-combined"
                            : "signed-packed")
                         : (state->row_use_fused_y
                            ? "fused" : "cusparse")))
                  << std::endl;
    }
    return true;
}

bool rebuild_sieved_row_delta_workspace(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (!state->row_built ||
        state->row_active_count < state->row_base_count) {
        return false;
    }
    const int delta_count =
        state->row_active_count - state->row_base_count;
    destroy_sieved_row_delta_workspace(state);
    if (delta_count == 0) return true;
    const auto start = std::chrono::steady_clock::now();

    count_delta_rows_by_warp_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->y_bar_mask, state->row_base_mask,
        state->row_active_count_by_warp_device, workspace->m);
    std::size_t select_scan_temp_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, select_scan_temp_bytes,
        state->row_active_count_by_warp_device,
        state->row_active_count_by_warp_device,
        state->row_active_count_warp_count, workspace->stream));
    ensure_device_byte_capacity(
        &state->construction_temp, &state->construction_temp_capacity,
        select_scan_temp_bytes);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        state->construction_temp, select_scan_temp_bytes,
        state->row_active_count_by_warp_device,
        state->row_active_count_by_warp_device,
        state->row_active_count_warp_count, workspace->stream));
    allocate_device(&state->row_delta_to_original, delta_count);
    scatter_delta_row_indices_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        state->y_bar_mask, state->row_base_mask,
        state->row_active_count_by_warp_device,
        state->row_delta_to_original, workspace->m);

    sparseMatrix &delta_A = state->row_delta_A;
    delta_A.row = delta_count;
    delta_A.col = workspace->n;
    allocate_device(
        &delta_A.rowPtr, static_cast<std::size_t>(delta_count) + 1);
    CUDA_CHECK(cudaMemsetAsync(
        delta_A.rowPtr, 0, sizeof(int), workspace->stream));
    selected_csr_row_lengths_kernel<<<
        HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        delta_A.rowPtr, state->row_delta_to_original,
        workspace->A->rowPtr, delta_count);
    std::size_t row_scan_temp_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        nullptr, row_scan_temp_bytes, delta_A.rowPtr + 1,
        delta_A.rowPtr + 1, delta_count, workspace->stream));
    ensure_device_byte_capacity(
        &state->construction_temp, &state->construction_temp_capacity,
        row_scan_temp_bytes);
    CUDA_CHECK(cub::DeviceScan::InclusiveSum(
        state->construction_temp, row_scan_temp_bytes,
        delta_A.rowPtr + 1, delta_A.rowPtr + 1,
        delta_count, workspace->stream));
    int delta_nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &delta_nnz, delta_A.rowPtr + delta_count, sizeof(int),
        cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    delta_A.numElements = delta_nnz;
    allocate_device(&delta_A.colIndex, delta_nnz);
    allocate_device(&delta_A.value, delta_nnz);
    if (delta_nnz > 0) {
        copy_selected_csr_rows_kernel<<<
            delta_count, 256, 0, workspace->stream>>>(
            delta_A.colIndex, delta_A.value, delta_A.rowPtr,
            state->row_delta_to_original, workspace->A->rowPtr,
            workspace->A->colIndex, workspace->A->value, delta_count);
    }
    transpose_csr(
        delta_A, &state->row_delta_AT, workspace->stream,
        state->transpose_handle, &state->construction_temp,
        &state->construction_temp_capacity);
    if (!state->use_sieved_row_y) {
        if (delta_nnz > 0) {
            remap_sieved_row_columns_kernel<<<
                HPRLP_NUM_BLOCKS(delta_nnz), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_delta_AT.colIndex,
                state->row_delta_to_original, delta_nnz);
        }
        state->row_delta_AT.col = workspace->m;
    }
    state->row_delta_count = delta_count;
    if (state->use_sieved_row_y) {
        allocate_device(&state->row_delta_y, delta_count);
        allocate_device(&state->row_delta_last_y, delta_count);
        allocate_device(&state->row_delta_lower, delta_count);
        allocate_device(&state->row_delta_upper, delta_count);
        gather_sieved_row_state_kernel<<<
            HPRLP_NUM_BLOCKS(delta_count), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->row_delta_y, state->row_delta_last_y,
            state->row_delta_lower, state->row_delta_upper,
            workspace->y, workspace->last_y,
            workspace->AL, workspace->AU,
            state->row_delta_to_original, delta_count);
    }
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->row_build_time += std::chrono::duration<HPRLP_FLOAT>(
        std::chrono::steady_clock::now() - start).count();
    return true;
}

void enqueue_sieved_row_iteration_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (state->row_use_packed_dictionary_x) {
        const HPRLP_packed_dictionary_x_view_gpu view{
            workspace->x, workspace->x_hat,
            workspace->l, workspace->u, workspace->x_bound_type,
            workspace->c, workspace->last_x, state->row_scaled_y,
            workspace->inverse_col_norm,
            workspace->unit_scaled_x_hat, workspace->packed_state_plan,
            workspace->coefficient_dictionary,
            state->row_AT_packed_entries_u32, state->row_AT.rowPtr,
            workspace->packed_dictionary_code_bits,
            state->row_AT_rows_short, state->row_AT_short_count,
            state->row_AT_rows_medium, state->row_AT_medium_count,
            state->row_AT_rows_long, state->row_AT_long_count, true};
        hprlp_enqueue_packed_dictionary_x(
            view, workspace->Halpern_params,
            workspace->halpern_factors, kSievedSignedYThreads,
            workspace->stream);
    } else if (state->row_use_signed_x) {
        const HPRLP_signed_unit_x_packed_bucket_view_gpu view{
            {workspace->n, workspace->x, workspace->x_hat,
             workspace->l, workspace->u, workspace->x_bound_type,
             workspace->c, workspace->last_x, state->row_scaled_y,
             workspace->unit_scaled_x_hat, nullptr,
             workspace->inverse_col_norm, state->row_AT.rowPtr,
             nullptr, state->row_AT_packed_entries_u32},
            state->row_AT_rows_short, state->row_AT_short_count,
            state->row_AT_rows_medium, state->row_AT_medium_count,
            state->row_AT_rows_long, state->row_AT_long_count};
        hprlp_enqueue_signed_unit_x_packed_bucketed(
            view, workspace->Halpern_params, workspace->halpern_factors,
            kSievedSignedXThreads, kSievedSignedYThreads,
            workspace->stream);
    } else if (state->row_use_fused_x) {
        const HPRLP_FLOAT *const base_y = state->use_sieved_row_y
            ? state->row_y : workspace->y;
        const HPRLP_FLOAT *const delta_y = state->use_sieved_row_y
            ? state->row_delta_y : workspace->y;
        const int *const delta_row_ptr = state->row_delta_count > 0
            ? state->row_delta_AT.rowPtr : nullptr;
        if (workspace->A->rowPtr64 != nullptr) {
            if (state->row_AT.rowPtr64 != nullptr) {
                if (state->row_AT.colIndex64 != nullptr) {
                    hprlp_wide_fused_x_kernel<<<workspace->n, 256, 0,
                        workspace->stream>>>(
                        workspace->x, workspace->x_hat, workspace->l,
                        workspace->u, workspace->x_bound_type, workspace->c,
                        workspace->last_x, base_y, state->row_AT.rowPtr64,
                        state->row_AT.colIndex64, state->row_AT.value,
                        workspace->Halpern_params, workspace->halpern_factors,
                        nullptr, nullptr, 0, 0, workspace->n);
                } else {
                    hprlp_wide_fused_x_kernel<<<workspace->n, 256, 0,
                        workspace->stream>>>(
                        workspace->x, workspace->x_hat, workspace->l,
                        workspace->u, workspace->x_bound_type, workspace->c,
                        workspace->last_x, base_y, state->row_AT.rowPtr64,
                        state->row_AT.colIndex, state->row_AT.value,
                        workspace->Halpern_params, workspace->halpern_factors,
                        nullptr, nullptr, 0, 0, workspace->n);
                }
            } else {
                hprlp_wide_fused_x_kernel<<<workspace->n, 256, 0,
                    workspace->stream>>>(
                    workspace->x, workspace->x_hat, workspace->l,
                    workspace->u, workspace->x_bound_type, workspace->c,
                    workspace->last_x, base_y, state->row_AT.rowPtr,
                    state->row_AT.colIndex, state->row_AT.value,
                    workspace->Halpern_params, workspace->halpern_factors,
                    nullptr, nullptr, 0, 0, workspace->n);
            }
        } else {
        if (state->row_AT_short_count > 0) {
            fused_sieved_row_x_short_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_AT_short_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->x, workspace->x_hat,
                workspace->l, workspace->u, workspace->x_bound_type,
                workspace->c, workspace->last_x, base_y,
                state->row_AT.rowPtr, state->row_AT.colIndex,
                state->row_AT.value, delta_y, delta_row_ptr,
                state->row_delta_AT.colIndex,
                state->row_delta_AT.value, workspace->Halpern_params,
                workspace->halpern_factors, state->row_AT_rows_short,
                state->row_AT_short_count);
        }
        if (state->row_AT_warp_count > 0) {
            fused_sieved_row_x_warp_kernel<<<
                (state->row_AT_warp_count + 15) / 16, 512, 0,
                workspace->stream>>>(
                workspace->x, workspace->x_hat,
                workspace->l, workspace->u, workspace->x_bound_type,
                workspace->c, workspace->last_x, base_y,
                state->row_AT.rowPtr, state->row_AT.colIndex,
                state->row_AT.value, delta_y, delta_row_ptr,
                state->row_delta_AT.colIndex,
                state->row_delta_AT.value, workspace->Halpern_params,
                workspace->halpern_factors, state->row_AT_rows_warp,
                state->row_AT_warp_count);
        }
        }
    } else {
        CUSPARSE_spmvop_AT &at = state->row_spmv_AT;
        check_cusparse(hprlp_run_spmvop(
            at.cusparseHandle, at.operation, &at.alpha, &at.beta,
            at.y_cusparseDescr, at.ATy_cusparseDescr,
            at.ATy_cusparseDescr), "row-sieved AT SpMVOp");
        if (state->row_delta_count > 0) {
            update_sieved_row_x_with_delta_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->x, workspace->x_hat,
                workspace->l, workspace->u, workspace->ATy,
                workspace->c, workspace->last_x,
                state->use_sieved_row_y
                    ? state->row_delta_y : workspace->y,
                state->row_delta_AT.rowPtr,
                state->row_delta_AT.colIndex,
                state->row_delta_AT.value, workspace->Halpern_params,
                workspace->halpern_factors, workspace->n);
        } else {
            update_zx_normal_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->x, workspace->x_hat,
                workspace->l, workspace->u, workspace->ATy,
                workspace->c, workspace->last_x,
                workspace->Halpern_params, workspace->halpern_factors,
                workspace->n);
        }
    }

    if ((state->row_use_signed_y ||
         state->row_use_packed_dictionary_y) &&
        !state->row_use_signed_x &&
        !state->row_use_packed_dictionary_x) {
        vector_dot_product_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            workspace->x_hat, workspace->inverse_col_norm,
            workspace->unit_scaled_x_hat, workspace->n, false);
    }

    if (state->row_use_packed_dictionary_y) {
        const HPRLP_packed_dictionary_y_view_gpu view{
            state->row_y, state->row_lower, state->row_upper,
            state->row_bound_type, state->row_last_y,
            workspace->unit_scaled_x_hat, state->row_inverse_row_norm,
            state->row_use_packed_dictionary_x
                ? state->row_scaled_y : nullptr,
            nullptr, HPRLPPackedStatePlan{},
            workspace->A_coefficient_dictionary,
            state->row_A_packed_entries_u32, state->row_A.rowPtr,
            workspace->A_packed_dictionary_code_bits,
            state->row_A_rows_short, state->row_A_short_count,
            state->row_A_rows_medium, state->row_A_medium_count,
            state->row_A_rows_long, state->row_A_long_count,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            true};
        hprlp_enqueue_packed_dictionary_y(
            view, workspace->Halpern_params,
            workspace->halpern_factors, kSievedSignedYThreads,
            workspace->stream);
    } else if (state->row_use_signed_y) {
        // Signed Y kernels always materialize their scaled-y cache, even
        // when the current X backend does not consume it.
        HPRLP_FLOAT *const scaled_y_output = state->row_scaled_y;
        if (state->row_signed_y_uses_combined) {
            const HPRLP_signed_unit_y_combined_view_gpu view{
                state->row_base_count, state->row_y,
                state->row_lower, state->row_upper,
                state->row_bound_type, state->row_last_y,
                workspace->unit_scaled_x_hat, nullptr, scaled_y_output,
                nullptr, state->row_inverse_row_norm,
                state->row_A.rowPtr, nullptr,
                state->row_A_packed_entries_u32,
                state->row_A_rows_medium, state->row_A_medium_count,
                state->row_A_rows_long, state->row_A_long_count,
                nullptr, nullptr, nullptr, nullptr, nullptr};
            hprlp_enqueue_signed_unit_y_combined(
                view, workspace->Halpern_params,
                workspace->halpern_factors, kSievedSignedYThreads,
                workspace->stream);
        } else if (state->row_signed_y_uses_scalar) {
            const HPRLP_signed_unit_y_scalar_view_gpu view{
                state->row_base_count, state->row_y,
                state->row_lower, state->row_upper,
                state->row_bound_type, state->row_last_y,
                workspace->unit_scaled_x_hat, nullptr, scaled_y_output,
                nullptr, state->row_inverse_row_norm,
                state->row_A.rowPtr, nullptr,
                state->row_A_packed_entries_u32};
            hprlp_enqueue_signed_unit_y_scalar(
                view, workspace->Halpern_params,
                workspace->halpern_factors, kSievedSignedXThreads,
                workspace->stream);
        } else {
            const HPRLP_signed_unit_y_bucket_view_gpu view{
                {state->row_base_count, state->row_y,
                 state->row_lower, state->row_upper,
                 state->row_bound_type, state->row_last_y,
                 workspace->unit_scaled_x_hat, nullptr, scaled_y_output,
                 nullptr, state->row_inverse_row_norm,
                 state->row_A.rowPtr, nullptr,
                 state->row_A_packed_entries_u32},
                state->row_A_rows_short, state->row_A_short_count,
                state->row_A_rows_medium, state->row_A_medium_count,
                state->row_A_rows_long, state->row_A_long_count,
                nullptr, nullptr, nullptr, nullptr};
            hprlp_enqueue_signed_unit_y_bucketed(
                view, workspace->Halpern_params,
                workspace->halpern_factors, kSievedSignedXThreads,
                kSievedSignedYThreads, workspace->stream);
        }
    } else if (state->row_use_fused_y) {
        HPRLP_FLOAT *const y = state->use_sieved_row_y
            ? state->row_y : workspace->y;
        const HPRLP_FLOAT *const lower = state->use_sieved_row_y
            ? state->row_lower : workspace->AL;
        const HPRLP_FLOAT *const upper = state->use_sieved_row_y
            ? state->row_upper : workspace->AU;
        const HPRLP_FLOAT *const last_y = state->use_sieved_row_y
            ? state->row_last_y : workspace->last_y;
        const int *const active_to_original = state->use_sieved_row_y
            ? nullptr : state->row_active_to_original;
        if (workspace->A->rowPtr64 != nullptr) {
            if (state->row_base_count > 0) {
                if (state->row_A.rowPtr64 != nullptr) {
                    if (state->row_A.colIndex64 != nullptr) {
                        hprlp_wide_fused_y_kernel<<<
                            state->row_base_count, 256, 0,
                            workspace->stream>>>(
                            y, lower, upper, state->row_bound_type,
                            last_y, workspace->x_hat,
                            state->row_A.rowPtr64,
                            state->row_A.colIndex64, state->row_A.value,
                            workspace->Halpern_params,
                            workspace->halpern_factors, nullptr, nullptr,
                            nullptr, 0, 0, state->row_base_count);
                    } else {
                        hprlp_wide_fused_y_kernel<<<
                            state->row_base_count, 256, 0,
                            workspace->stream>>>(
                            y, lower, upper, state->row_bound_type,
                            last_y, workspace->x_hat,
                            state->row_A.rowPtr64,
                            state->row_A.colIndex, state->row_A.value,
                            workspace->Halpern_params,
                            workspace->halpern_factors, nullptr, nullptr,
                            nullptr, 0, 0, state->row_base_count);
                    }
                } else {
                    hprlp_wide_fused_y_kernel<<<
                        state->row_base_count, 256, 0,
                        workspace->stream>>>(
                        y, lower, upper, state->row_bound_type,
                        last_y, workspace->x_hat, state->row_A.rowPtr,
                        state->row_A.colIndex, state->row_A.value,
                        workspace->Halpern_params,
                        workspace->halpern_factors, nullptr, nullptr,
                        nullptr, 0, 0, state->row_base_count);
                }
            }
        } else {
        if (state->row_A_short_count > 0) {
            fused_sieved_row_y_short_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_A_short_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                y, lower, upper, last_y, workspace->x_hat,
                state->row_A.rowPtr, state->row_A.colIndex,
                state->row_A.value, active_to_original,
                workspace->Halpern_params, workspace->halpern_factors,
                state->row_A_rows_short, state->row_A_short_count);
        }
        if (state->row_A_warp_count > 0) {
            fused_sieved_row_y_warp_kernel<<<
                (state->row_A_warp_count + 15) / 16, 512, 0,
                workspace->stream>>>(
                y, lower, upper, last_y, workspace->x_hat,
                state->row_A.rowPtr, state->row_A.colIndex,
                state->row_A.value, active_to_original,
                workspace->Halpern_params, workspace->halpern_factors,
                state->row_A_rows_warp, state->row_A_warp_count);
        }
        }
    } else {
        CUSPARSE_spmvop_A &a = state->row_spmv_A;
        check_cusparse(hprlp_run_spmvop(
            a.cusparseHandle, a.operation, &a.alpha, &a.beta,
            a.x_hat_cusparseDescr, a.Ax_cusparseDescr,
            a.Ax_cusparseDescr), "row-sieved A SpMVOp");
        if (state->use_sieved_row_y) {
            update_sieved_row_y_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_y, state->row_lower, state->row_upper,
                state->row_Ax, state->row_last_y,
                workspace->Halpern_params, workspace->halpern_factors,
                state->row_base_count);
        } else {
            update_sieved_row_y_full_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU,
                state->row_Ax, workspace->last_y,
                state->row_active_to_original,
                workspace->Halpern_params, workspace->halpern_factors,
                state->row_base_count);
        }
    }
    if (state->row_delta_count > 0) {
        if (state->use_sieved_row_y) {
            update_sieved_row_delta_y_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_delta_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_delta_y, state->row_delta_lower,
                state->row_delta_upper, state->row_delta_last_y,
                workspace->x_hat,
                state->row_delta_A.rowPtr, state->row_delta_A.colIndex,
                state->row_delta_A.value,
                workspace->Halpern_params, workspace->halpern_factors,
                state->row_delta_count);
        } else {
            update_sieved_row_delta_y_full_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_delta_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU,
                workspace->last_y, workspace->x_hat,
                state->row_delta_A.rowPtr, state->row_delta_A.colIndex,
                state->row_delta_A.value,
                state->row_delta_to_original,
                workspace->Halpern_params, workspace->halpern_factors,
                state->row_delta_count);
        }
    }
    if ((state->row_use_signed_x ||
         state->row_use_packed_dictionary_x) &&
        !state->row_use_signed_y &&
        !state->row_use_packed_dictionary_y) {
        vector_dot_product_kernel<<<
            HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->row_y, state->row_inverse_row_norm,
            state->row_scaled_y, state->row_base_count, false);
    }
}

void profile_sieved_row_backend_candidates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters,
    int iteration) {
    if (workspace == nullptr || state == nullptr ||
        state->row_backend_profile_done || state->row_delta_count != 0) {
        return;
    }
    constexpr int short_probe_iterations = 3;
    constexpr int finalist_probe_iterations = 8;
    constexpr double minimum_improvement = 0.05;
    constexpr double early_abort_ratio = 1.50;
    const auto total_started = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));

    HPRLP_FLOAT *saved_x = nullptr;
    HPRLP_FLOAT *saved_x_hat = nullptr;
    HPRLP_FLOAT *saved_y = nullptr;
    const int y_count = state->use_sieved_row_y
        ? state->row_base_count : workspace->m;
    HPRLP_FLOAT *const active_y = state->use_sieved_row_y
        ? state->row_y : workspace->y;
    allocate_device(&saved_x, workspace->n);
    allocate_device(&saved_x_hat, workspace->n);
    allocate_device(&saved_y, y_count);
    if (workspace->n > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            saved_x, workspace->x,
            static_cast<std::size_t>(workspace->n) * sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
        CUDA_CHECK(cudaMemcpyAsync(
            saved_x_hat, workspace->x_hat,
            static_cast<std::size_t>(workspace->n) * sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
    }
    if (y_count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            saved_y, active_y,
            static_cast<std::size_t>(y_count) * sizeof(HPRLP_FLOAT),
            cudaMemcpyDeviceToDevice, workspace->stream));
    }

    const bool saved_fused_x = state->row_use_fused_x;
    const bool saved_fused_y = state->row_use_fused_y;
    const bool saved_signed_x = state->row_use_signed_x;
    const bool saved_signed_y = state->row_use_signed_y;
    const bool saved_dictionary_x =
        state->row_use_packed_dictionary_x;
    const bool saved_dictionary_y =
        state->row_use_packed_dictionary_y;

    auto restore_vectors = [&]() {
        if (workspace->n > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                workspace->x, saved_x,
                static_cast<std::size_t>(workspace->n) *
                    sizeof(HPRLP_FLOAT),
                cudaMemcpyDeviceToDevice, workspace->stream));
            CUDA_CHECK(cudaMemcpyAsync(
                workspace->x_hat, saved_x_hat,
                static_cast<std::size_t>(workspace->n) *
                    sizeof(HPRLP_FLOAT),
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        if (y_count > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                active_y, saved_y,
                static_cast<std::size_t>(y_count) * sizeof(HPRLP_FLOAT),
                cudaMemcpyDeviceToDevice, workspace->stream));
        }
        if (state->row_scaled_y != nullptr &&
            state->row_inverse_row_norm != nullptr &&
            state->row_base_count > 0) {
            vector_dot_product_kernel<<<
                HPRLP_NUM_BLOCKS(state->row_base_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->row_y, state->row_inverse_row_norm,
                state->row_scaled_y, state->row_base_count, false);
        }
    };
    auto configure_generic = [&](bool fused_x, bool fused_y) {
        state->row_use_fused_x = fused_x;
        state->row_use_fused_y = fused_y;
        state->row_use_signed_x = false;
        state->row_use_signed_y = false;
        state->row_use_packed_dictionary_x = false;
        state->row_use_packed_dictionary_y = false;
    };
    auto restore_backend = [&]() {
        state->row_use_fused_x = saved_fused_x;
        state->row_use_fused_y = saved_fused_y;
        state->row_use_signed_x = saved_signed_x;
        state->row_use_signed_y = saved_signed_y;
        state->row_use_packed_dictionary_x = saved_dictionary_x;
        state->row_use_packed_dictionary_y = saved_dictionary_y;
    };

    cudaEvent_t event_start = nullptr;
    cudaEvent_t event_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&event_start));
    CUDA_CHECK(cudaEventCreate(&event_stop));
    struct RowBackendCandidate {
        bool incumbent = false;
        bool fused_x = false;
        bool fused_y = false;
        double short_ms = std::numeric_limits<double>::infinity();
        double final_ms = std::numeric_limits<double>::infinity();
        bool finalist = false;
    };
    std::vector<RowBackendCandidate> candidates;
    candidates.reserve(5);
    candidates.push_back(RowBackendCandidate{
        true, saved_fused_x, saved_fused_y});
    auto add_generic = [&](bool fused_x, bool fused_y) {
        const bool incumbent_is_generic =
            !saved_signed_x && !saved_signed_y &&
            !saved_dictionary_x && !saved_dictionary_y;
        if (incumbent_is_generic && saved_fused_x == fused_x &&
            saved_fused_y == fused_y) {
            return;
        }
        candidates.push_back(RowBackendCandidate{
            false, fused_x, fused_y});
    };
    add_generic(false, false);
    add_generic(true, false);
    add_generic(false, true);
    add_generic(true, true);

    auto configure_candidate = [&](const RowBackendCandidate &candidate) {
        if (candidate.incumbent) {
            restore_backend();
        } else {
            configure_generic(candidate.fused_x, candidate.fused_y);
        }
    };
    auto time_candidate = [&](RowBackendCandidate &candidate,
                              int probe_iterations) {
        configure_candidate(candidate);
        restore_vectors();
        enqueue_sieved_row_iteration_updates(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        restore_vectors();
        CUDA_CHECK(cudaEventRecord(event_start, workspace->stream));
        for (int probe = 0; probe < probe_iterations; ++probe) {
            enqueue_sieved_row_iteration_updates(workspace, state);
        }
        CUDA_CHECK(cudaEventRecord(event_stop, workspace->stream));
        CUDA_CHECK(cudaEventSynchronize(event_stop));
        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms, event_start, event_stop));
        return static_cast<double>(elapsed_ms) / probe_iterations;
    };
    for (RowBackendCandidate &candidate : candidates) {
        candidate.short_ms =
            time_candidate(candidate, short_probe_iterations);
    }
    const double incumbent_short_ms = candidates.front().short_ms;
    int best_alternate = -1;
    for (int index = 1; index < static_cast<int>(candidates.size());
         ++index) {
        if (candidates[index].short_ms <
            (best_alternate >= 0
                ? candidates[best_alternate].short_ms
                : std::numeric_limits<double>::infinity())) {
            best_alternate = index;
        }
    }
    candidates.front().finalist = true;
    candidates.front().final_ms = time_candidate(
        candidates.front(), finalist_probe_iterations);
    if (best_alternate >= 0 &&
        candidates[best_alternate].short_ms <=
            incumbent_short_ms * early_abort_ratio) {
        candidates[best_alternate].finalist = true;
        candidates[best_alternate].final_ms = time_candidate(
            candidates[best_alternate], finalist_probe_iterations);
    }
    auto combined_time = [&](const RowBackendCandidate &candidate) {
        if (!candidate.finalist || !std::isfinite(candidate.final_ms)) {
            return candidate.short_ms;
        }
        return (candidate.short_ms * short_probe_iterations +
                candidate.final_ms * finalist_probe_iterations) /
            (short_probe_iterations + finalist_probe_iterations);
    };
    const double incumbent_ms = combined_time(candidates.front());
    int selected = 0;
    double selected_ms = incumbent_ms;
    if (best_alternate >= 0 && candidates[best_alternate].finalist) {
        const double alternate_ms =
            combined_time(candidates[best_alternate]);
        if (std::isfinite(alternate_ms) && alternate_ms < selected_ms) {
            selected = best_alternate;
            selected_ms = alternate_ms;
        }
    }
    const double probe_total_ms = 1000.0 * std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    const double saved_ms = incumbent_ms - selected_ms;
    const double improvement = incumbent_ms > 0.0
        ? saved_ms / incumbent_ms : 0.0;
    const double payback_iterations = saved_ms > 0.0
        ? probe_total_ms / saved_ms
        : std::numeric_limits<double>::infinity();
    const int remaining_iterations = parameters != nullptr
        ? std::max(0, parameters->max_iter - iteration) : 0;
    if (!sieved_row_compressed_autotune_enabled() ||
        (selected != 0 &&
         (improvement < minimum_improvement ||
          payback_iterations > remaining_iterations))) {
        selected = 0;
        selected_ms = incumbent_ms;
    }

    const RowBackendCandidate &choice = candidates[selected];
    configure_candidate(choice);
    state->row_selected_use_fused_x = state->row_use_fused_x;
    state->row_selected_use_fused_y = state->row_use_fused_y;
    state->row_selected_use_signed_x = state->row_use_signed_x;
    state->row_selected_use_signed_y = state->row_use_signed_y;
    state->row_selected_use_packed_dictionary_x =
        state->row_use_packed_dictionary_x;
    state->row_selected_use_packed_dictionary_y =
        state->row_use_packed_dictionary_y;
    restore_vectors();
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    CUDA_CHECK(cudaEventDestroy(event_start));
    CUDA_CHECK(cudaEventDestroy(event_stop));
    CUDA_CHECK(cudaFree(saved_x));
    CUDA_CHECK(cudaFree(saved_x_hat));
    CUDA_CHECK(cudaFree(saved_y));
    auto generic_backend_name = [](bool fused_x, bool fused_y) {
        if (fused_x && fused_y) return std::string("fused/fused");
        if (fused_x) return std::string("fused/cusparse");
        if (fused_y) return std::string("cusparse/fused");
        return std::string("cusparse/cusparse");
    };
    auto incumbent_backend_name = [&]() {
        const char *const x = saved_dictionary_x
            ? "packed-dictionary"
            : (saved_signed_x ? "signed-packed"
               : (saved_fused_x ? "fused" : "cusparse"));
        const char *const y = saved_dictionary_y
            ? "packed-dictionary"
            : (saved_signed_y
                ? (state->row_signed_y_uses_combined
                    ? "signed-packed-combined" : "signed-packed")
                : (saved_fused_y ? "fused" : "cusparse"));
        return std::string(x) + "/" + y;
    };
    auto backend_name = [&](const RowBackendCandidate &candidate) {
        return candidate.incumbent
            ? incumbent_backend_name()
            : generic_backend_name(candidate.fused_x, candidate.fused_y);
    };
    std::cout << "  row compressed autotune: iteration=" << iteration
              << ", active_rows="
              << state->row_base_count << "/" << workspace->m
              << ", nnz=" << state->row_A.numElements << "/"
              << workspace->A->numElements
              << ", short_probes=" << short_probe_iterations
              << ", finalist_probes=" << finalist_probe_iterations
              << ", probe_total_ms=" << std::fixed
              << std::setprecision(3) << probe_total_ms << std::endl;
    for (const RowBackendCandidate &candidate : candidates) {
        std::cout << "    candidate=" << backend_name(candidate)
                  << " short_ms=" << std::fixed
                  << std::setprecision(6) << candidate.short_ms;
        if (candidate.finalist) {
            std::cout << " combined_ms=" << combined_time(candidate);
        } else {
            std::cout << " early_rejected=1";
        }
        std::cout << std::endl;
    }
    std::cout << "    selected=" << backend_name(choice)
              << " incumbent=" << backend_name(candidates.front())
              << " measured_improvement=" << std::fixed
              << std::setprecision(4) << improvement
              << " payback_iterations=" << std::setprecision(1)
              << payback_iterations
                  << std::endl;
    std::cout << std::defaultfloat << std::setprecision(2);
    state->row_backend_profile_done = true;
}

void capture_sieved_row_graphs(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    destroy_sieved_row_graph(state);
    CUDA_CHECK(cudaStreamBeginCapture(
        workspace->stream, cudaStreamCaptureModeGlobal));
    enqueue_sieved_row_iteration_updates(workspace, state);
    advance_halpern_factors(workspace);
    CUDA_CHECK(cudaStreamEndCapture(workspace->stream, &state->row_graph));
    CUDA_CHECK(cudaGraphInstantiate(
        &state->row_graph_exec, state->row_graph, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(
        workspace->stream, cudaStreamCaptureModeGlobal));
    HPRLP_FLOAT *const canonical_halpern_factors =
        workspace->halpern_factors;
    prepare_halpern_factor_batch_kernel<<<1, 1, 0, workspace->stream>>>(
        workspace->halpern_inner, canonical_halpern_factors,
        workspace->halpern_factor_batch, HPRLP_NORMAL_GRAPH_BATCH_SIZE);
    for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
        workspace->halpern_factors = workspace->halpern_factor_batch + 2 * i;
        enqueue_sieved_row_iteration_updates(workspace, state);
    }
    workspace->halpern_factors = canonical_halpern_factors;
    CUDA_CHECK(cudaStreamEndCapture(
        workspace->stream, &state->row_graph_batch));
    CUDA_CHECK(cudaGraphInstantiate(
        &state->row_graph_exec_batch, state->row_graph_batch,
        nullptr, nullptr, 0));
}
