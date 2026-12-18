// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Initial selected column storage and certified backend metadata.

bool build_sieved_workspace(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters,
    int iteration) {
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    const auto start = std::chrono::steady_clock::now();

    // Julia's findall(x_bar_mask .== INTERIOR) is a stable device-side
    // selection.  A warp-count prefix scan followed by an ordered scatter
    // preserves that exact ascending original-column order without copying
    // the full mask to host.
    if (workspace->n > 0) {
        count_interior_columns_by_warp_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->x_bar_mask, state->free_count_by_warp_device,
            workspace->n);
        std::size_t select_scan_temp_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            nullptr, select_scan_temp_bytes,
            state->free_count_by_warp_device,
            state->free_count_by_warp_device,
            state->free_count_warp_count, workspace->stream));
        ensure_device_byte_capacity(
            &state->construction_temp,
            &state->construction_temp_capacity,
            select_scan_temp_bytes);
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
            state->construction_temp, select_scan_temp_bytes,
            state->free_count_by_warp_device,
            state->free_count_by_warp_device,
            state->free_count_warp_count, workspace->stream));
        scatter_interior_column_indices_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            state->x_bar_mask, state->free_count_by_warp_device,
            state->delta_indices_device, workspace->n);
    }
    state->base_count = state->free_count;
    state->delta_work_accum = 0;

    allocate_device(&state->free_to_original, state->free_count);
    if (state->free_count > 0) {
        CUDA_CHECK(cudaMemcpyAsync(
            state->free_to_original, state->delta_indices_device,
            static_cast<std::size_t>(state->free_count) * sizeof(int),
            cudaMemcpyDeviceToDevice, workspace->stream));
    }

    if (hprlp_sparse_has_64bit_offsets(workspace->AT)) {
        build_selected_csr_from_wide_source(
            workspace, state, workspace->AT,
            state->free_to_original, state->free_count,
            &state->AT, &state->A);
        state->base_sieved_nnz = state->AT.numElements;
    } else {
    state->AT.row = state->free_count;
    state->AT.col = workspace->m;
    allocate_device(
        &state->AT.rowPtr, static_cast<std::size_t>(state->free_count) + 1);
    CUDA_CHECK(cudaMemsetAsync(
        state->AT.rowPtr, 0, sizeof(int), workspace->stream));
    if (state->free_count > 0) {
        selected_csr_row_lengths_kernel<<<
            HPRLP_NUM_BLOCKS(state->free_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->AT.rowPtr, state->free_to_original,
            workspace->AT->rowPtr, state->free_count);
    }

    std::size_t scan_temp_bytes = 0;
    if (state->free_count > 0) {
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, scan_temp_bytes, state->AT.rowPtr + 1,
            state->AT.rowPtr + 1, state->free_count, workspace->stream));
        ensure_device_byte_capacity(
            &state->construction_temp,
            &state->construction_temp_capacity,
            scan_temp_bytes);
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            state->construction_temp, scan_temp_bytes,
            state->AT.rowPtr + 1,
            state->AT.rowPtr + 1, state->free_count, workspace->stream));
    }
    int sieved_nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &sieved_nnz, state->AT.rowPtr + state->free_count, sizeof(int),
        cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->AT.numElements = sieved_nnz;
    state->base_sieved_nnz = sieved_nnz;
    allocate_device(&state->AT.colIndex, sieved_nnz);
    allocate_device(&state->AT.value, sieved_nnz);
    if (state->free_count > 0 && sieved_nnz > 0) {
        copy_selected_csr_rows_kernel<<<
            state->free_count, 256, 0, workspace->stream>>>(
            state->AT.colIndex, state->AT.value, state->AT.rowPtr,
            state->free_to_original, workspace->AT->rowPtr,
            workspace->AT->colIndex, workspace->AT->value,
            state->free_count);
    }
    transpose_csr(
        state->AT, &state->A, workspace->stream,
        state->transpose_handle, &state->construction_temp,
        &state->construction_temp_capacity);
    }
    if (hprlp_sparse_has_64bit_offsets(workspace->AT) &&
        (state->AT.rowPtr64 != nullptr ||
         state->A.rowPtr64 != nullptr)) {
        return finish_selected_csr_from_wide_source(
            workspace, state, parameters, iteration, start);
    }
    // A wide source can sieved below INT32_MAX. In that case the retained
    // CSR is genuinely 32-bit and may use the normal sieved backend probes.
    allocate_device(&state->AT_row_buckets, state->free_count);
    allocate_device(&state->A_row_buckets, workspace->m);
    CUDA_CHECK(cudaMemsetAsync(
        state->base_row_analysis_device, 0,
        2 * kSievedRowAnalysisFields * sizeof(int), workspace->stream));
    if (state->free_count > 0) {
        analyze_sieved_rows_kernel<<<
            HPRLP_NUM_BLOCKS(state->free_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->AT.rowPtr, state->AT_row_buckets,
            state->base_row_analysis_device, state->free_count);
    }
    if (workspace->m > 0) {
        analyze_sieved_rows_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->A.rowPtr, state->A_row_buckets,
            state->base_row_analysis_device + kSievedRowAnalysisFields,
            workspace->m);
    }
    int row_analysis[2 * kSievedRowAnalysisFields] = {};
    CUDA_CHECK(cudaMemcpyAsync(
        row_analysis, state->base_row_analysis_device,
        sizeof(row_analysis), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    const int *const at_analysis = row_analysis;
    const int *const a_analysis =
        row_analysis + kSievedRowAnalysisFields;
    state->AT_short_count = at_analysis[kSievedRowShortCount];
    state->AT_warp_count = at_analysis[kSievedRowWarpCount];
    state->AT_rows_short = state->AT_short_count > 0
        ? state->AT_row_buckets : nullptr;
    state->AT_rows_warp = state->AT_warp_count > 0
        ? state->AT_row_buckets + state->free_count - state->AT_warp_count
        : nullptr;
    state->A_short_count = a_analysis[kSievedRowShortCount];
    state->A_warp_count = a_analysis[kSievedRowWarpCount];
    state->A_rows_short = state->A_short_count > 0
        ? state->A_row_buckets : nullptr;
    state->A_rows_warp = state->A_warp_count > 0
        ? state->A_row_buckets + workspace->m - state->A_warp_count
        : nullptr;
    const bool seed_fused_x = workspace->sieved_backend_autotune_done
        ? workspace->sieved_use_fused_x
        : workspace->x_backend == HPRLPXBackend::GenericFused;
    const bool seed_fused_y = workspace->sieved_backend_autotune_done
        ? workspace->sieved_use_fused_y
        : workspace->y_backend == HPRLPYBackend::GenericFused;
    state->use_fused_x = parameters != nullptr &&
        !parameters->CUSPARSE_spmv && seed_fused_x;
    state->use_fused_y = parameters != nullptr &&
        !parameters->CUSPARSE_spmv && seed_fused_y;
    const bool selected_unit_y_backend =
        workspace->x_backend == HPRLPXBackend::UnitFactorized &&
        (workspace->y_backend == HPRLPYBackend::UnitColTile ||
         workspace->y_backend == HPRLPYBackend::UnitColTileZeroBitset ||
         workspace->y_backend == HPRLPYBackend::UnitActiveScatter);
    state->use_unit_factorized = parameters != nullptr &&
        !parameters->CUSPARSE_spmv && selected_unit_y_backend &&
        workspace->unit_operator_x_ready && workspace->unit_coltile_ready &&
        workspace->uniform_unit_sign != 0 &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_y != nullptr &&
        workspace->unit_AT_col_index_u16 != nullptr &&
        workspace->m <= 65536;
    state->use_unit_active_scatter = state->use_unit_factorized &&
        workspace->y_backend == HPRLPYBackend::UnitActiveScatter;
    const int sieved_max_AT_row_nnz =
        at_analysis[kSievedRowMaxNnz];
    const int sieved_max_A_row_nnz =
        a_analysis[kSievedRowMaxNnz];
    const bool selected_signed_split_x =
        workspace->x_backend == HPRLPXBackend::SignedUnitSplitU16;
    const bool selected_signed_packed_x =
        workspace->x_backend == HPRLPXBackend::SignedUnitPacked;
    const bool selected_signed_combined_y =
        workspace->y_backend == HPRLPYBackend::SignedUnitPackedCombined;
    const bool selected_signed_packed_y =
        workspace->y_backend == HPRLPYBackend::SignedUnitPacked;
    const bool selected_signed_y =
        selected_signed_combined_y || selected_signed_packed_y;
    const bool sieved_signed_x_is_scalar = hprlp_all_rows_fit_scalar(
        state->free_count, sieved_max_AT_row_nnz,
        HPRLP_UNIT_SCALAR_ROW_MAX_NNZ);
    const bool signed_x_shape_supported =
        (selected_signed_split_x && workspace->m <= 65536 &&
         sieved_signed_x_is_scalar) ||
        selected_signed_packed_x;
    state->use_signed_factorized = parameters != nullptr &&
        !parameters->CUSPARSE_spmv && selected_signed_y &&
        signed_x_shape_supported &&
        workspace->signed_unit_operator_ready &&
        workspace->signed_unit_operator != nullptr &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_y != nullptr;
    state->signed_x_uses_split_u16 = state->use_signed_factorized &&
        selected_signed_split_x;
    state->signed_x_uses_scalar = state->use_signed_factorized &&
        sieved_signed_x_is_scalar;
    const bool sieved_signed_y_is_scalar = hprlp_all_rows_fit_scalar(
        workspace->m, sieved_max_A_row_nnz,
        HPRLP_UNIT_SCALAR_ROW_MAX_NNZ);
    const bool sieved_prefers_combined_y =
        !sieved_signed_y_is_scalar &&
        static_cast<long long>(state->A_short_count) * 100 >=
            static_cast<long long>(workspace->m) * 99;
    state->signed_y_uses_combined = state->use_signed_factorized &&
        (selected_signed_combined_y || sieved_prefers_combined_y);
    state->signed_y_uses_scalar = state->use_signed_factorized &&
        selected_signed_packed_y && !state->signed_y_uses_combined &&
        sieved_signed_y_is_scalar;
    state->signed_AT_uses_u16 = state->use_signed_factorized &&
        !state->signed_x_uses_split_u16 && workspace->m <= 32768;
    state->signed_A_uses_u16 = state->use_signed_factorized &&
        state->free_count > 0 && state->free_count <= 32768;
    if (state->use_signed_factorized &&
        !state->signed_x_uses_scalar) {
        state->signed_AT_medium_count =
            at_analysis[kSievedRowMediumCount];
        state->signed_AT_long_count =
            at_analysis[kSievedRowLongCount];
        build_device_medium_long_buckets(
            state->AT.rowPtr, state->free_count,
            state->signed_AT_medium_count, state->signed_AT_long_count,
            &state->signed_AT_row_buckets,
            &state->signed_AT_rows_medium, &state->signed_AT_rows_long,
            state->base_row_analysis_device, workspace->stream);
    }
    if (state->signed_y_uses_combined ||
        (state->use_signed_factorized &&
         !state->signed_y_uses_scalar)) {
        state->signed_A_medium_count =
            a_analysis[kSievedRowMediumCount];
        state->signed_A_long_count =
            a_analysis[kSievedRowLongCount];
        build_device_medium_long_buckets(
            state->A.rowPtr, workspace->m,
            state->signed_A_medium_count, state->signed_A_long_count,
            &state->signed_A_row_buckets,
            &state->signed_A_rows_medium, &state->signed_A_rows_long,
            state->base_row_analysis_device, workspace->stream);
    }
    state->use_signed_empty_row_batch =
        !workspace->pair_observation &&
        state->use_signed_factorized && state->signed_y_uses_combined;
    if (state->use_signed_empty_row_batch) {
        state->signed_A_short_nonempty_count =
            a_analysis[kSievedRowShortNonemptyCount];
        state->signed_A_empty_count =
            a_analysis[kSievedRowEmptyCount];
        state->use_signed_empty_row_batch =
            state->signed_A_empty_count >=
                kSievedSignedEmptyBatchMinimumRows;
        if (state->use_signed_empty_row_batch) {
            build_device_empty_short_buckets(
                state->A.rowPtr, workspace->m,
                state->signed_A_short_nonempty_count,
                state->signed_A_empty_count,
                &state->signed_A_empty_row_buckets,
                &state->signed_A_rows_short_nonempty,
                &state->signed_A_rows_empty,
                state->base_row_analysis_device, workspace->stream);
        }
    }
    const bool selected_fixed_degree_dictionary_x =
        workspace->x_backend ==
            HPRLPXBackend::FixedDegreePackedDictionary;
    const bool selected_packed_dictionary_x =
        workspace->x_backend == HPRLPXBackend::PackedDictionary ||
        selected_fixed_degree_dictionary_x;
    const bool selected_packed_dictionary_pair =
        selected_packed_dictionary_x &&
        workspace->y_backend == HPRLPYBackend::PackedDictionary;
    const auto packed_indices_fit = [](int index_count,
                                       unsigned code_bits) {
        if (index_count <= 0 || code_bits >= 32) return false;
        const unsigned index_bits = 32 - code_bits;
        const std::uint64_t capacity = UINT64_C(1) << index_bits;
        return static_cast<std::uint64_t>(index_count) <= capacity;
    };
    state->use_packed_dictionary_x = parameters != nullptr &&
        !parameters->CUSPARSE_spmv && selected_packed_dictionary_x &&
        workspace->dictionary_operator_x_ready &&
        workspace->packed_dictionary_storage ==
            HPRLPPackedDictionaryStorage::PackedU32 &&
        workspace->coefficient_dictionary != nullptr &&
        workspace->coefficient_dictionary_size > 0 &&
        workspace->AT_dictionary_packed_u32 != nullptr &&
        workspace->inverse_row_norm != nullptr &&
        workspace->inverse_col_norm != nullptr &&
        workspace->unit_scaled_y != nullptr &&
        packed_indices_fit(
            workspace->m, workspace->packed_dictionary_code_bits);
    state->use_packed_dictionary =
        state->use_packed_dictionary_x &&
        selected_packed_dictionary_pair &&
        workspace->dictionary_operator_y_ready &&
        workspace->A_packed_dictionary_storage ==
            HPRLPPackedDictionaryStorage::PackedU32 &&
        workspace->A_coefficient_dictionary != nullptr &&
        workspace->A_coefficient_dictionary_size > 0 &&
        workspace->A_dictionary_packed_u32 != nullptr &&
        workspace->unit_scaled_x_hat != nullptr &&
        packed_indices_fit(
            state->free_count,
            workspace->A_packed_dictionary_code_bits);
    const bool autotune_generic_sieved_backends =
        sieved_compressed_autotune_enabled() &&
        parameters != nullptr && !parameters->CUSPARSE_spmv &&
        !workspace->sieved_backend_autotune_done &&
        state->base_count > 0 && workspace->m > 0 &&
        !state->use_unit_factorized &&
        !state->use_signed_factorized &&
        !state->use_packed_dictionary_x;
    int uniform_sieved_AT_degree = 0;
    if (state->use_packed_dictionary_x && state->free_count > 0) {
        uniform_sieved_AT_degree = at_analysis[kSievedRowNonuniform] == 0
            ? at_analysis[kSievedRowFirstDegree] : 0;
        if (uniform_sieved_AT_degree < 1 ||
            uniform_sieved_AT_degree > HPRLP_SCALAR_ROW_MAX_NNZ) {
            uniform_sieved_AT_degree = 0;
        }
    }
    state->use_fixed_degree_dictionary_x =
        state->use_packed_dictionary_x &&
        selected_fixed_degree_dictionary_x &&
        uniform_sieved_AT_degree != 0;
    state->fixed_degree_dictionary_x_degree =
        state->use_fixed_degree_dictionary_x
            ? uniform_sieved_AT_degree : 0;
    if (state->use_packed_dictionary_x) {
        state->signed_AT_medium_count =
            at_analysis[kSievedRowMediumCount];
        state->signed_AT_long_count =
            at_analysis[kSievedRowLongCount];
        build_device_medium_long_buckets(
            state->AT.rowPtr, state->free_count,
            state->signed_AT_medium_count, state->signed_AT_long_count,
            &state->signed_AT_row_buckets,
            &state->signed_AT_rows_medium, &state->signed_AT_rows_long,
            state->base_row_analysis_device, workspace->stream);
    }
    if (state->use_packed_dictionary) {
        state->signed_A_medium_count =
            a_analysis[kSievedRowMediumCount];
        state->signed_A_long_count =
            a_analysis[kSievedRowLongCount];
        build_device_medium_long_buckets(
            state->A.rowPtr, workspace->m,
            state->signed_A_medium_count, state->signed_A_long_count,
            &state->signed_A_row_buckets,
            &state->signed_A_rows_medium, &state->signed_A_rows_long,
            state->base_row_analysis_device, workspace->stream);
        state->signed_A_empty_count =
            a_analysis[kSievedRowEmptyCount];
        state->use_dictionary_empty_row_batch =
            !workspace->pair_observation &&
            static_cast<long long>(state->signed_A_empty_count) * 100 >=
                static_cast<long long>(workspace->m) *
                    kSievedDictionaryEmptyBatchMinimumPercent;
        if (state->use_dictionary_empty_row_batch) {
            state->signed_A_short_nonempty_count =
                a_analysis[kSievedRowShortNonemptyCount];
            build_device_empty_short_buckets(
                state->A.rowPtr, workspace->m,
                state->signed_A_short_nonempty_count,
                state->signed_A_empty_count,
                &state->signed_A_empty_row_buckets,
                &state->signed_A_rows_short_nonempty,
                &state->signed_A_rows_empty,
                state->base_row_analysis_device, workspace->stream);
        }
    } else if (!state->use_signed_factorized &&
               !state->use_unit_active_scatter &&
               !state->use_unit_factorized &&
               (!state->use_fused_y ||
                autotune_generic_sieved_backends ||
                (state->defer_empty_rows_selected &&
                 !state->use_packed_dictionary_x &&
                 sieved_defer_empty_rows_enabled()))) {
        state->signed_A_empty_count =
            a_analysis[kSievedRowEmptyCount];
        state->use_cusparse_empty_row_batch =
            !workspace->pair_observation &&
            static_cast<long long>(state->signed_A_empty_count) * 100 >=
                static_cast<long long>(workspace->m) *
                    kSievedCusparseEmptyBatchMinimumPercent;
        if (state->use_cusparse_empty_row_batch) {
            state->signed_A_short_nonempty_count =
                a_analysis[kSievedRowShortNonemptyCount];
            build_device_empty_short_buckets(
                state->A.rowPtr, workspace->m,
                state->signed_A_short_nonempty_count,
                state->signed_A_empty_count,
                &state->signed_A_empty_row_buckets,
                &state->signed_A_rows_short_nonempty,
                &state->signed_A_rows_empty,
                state->base_row_analysis_device, workspace->stream);
        }
    }
    state->defer_empty_rows_to_observation =
        !workspace->pair_observation && sieved_defer_empty_rows_enabled() &&
        state->signed_A_rows_empty != nullptr &&
        state->signed_A_empty_count > 0 &&
        (state->use_signed_empty_row_batch ||
         state->use_dictionary_empty_row_batch ||
         state->use_cusparse_empty_row_batch);
    state->deferred_empty_pending_iterations = 0;
    const bool trace_base_empty_rows =
        std::getenv("HPRLP_TRACE_SIEVED_BASE_EMPTY") != nullptr;
    if ((parameters != nullptr && parameters->autotune_verbose) ||
        trace_base_empty_rows) {
        const char *const sieved_x_backend = state->use_packed_dictionary_x
            ? (state->use_fixed_degree_dictionary_x
                ? "fixed-degree-packed-dictionary"
                : "packed-dictionary")
            : (state->use_signed_factorized
            ? (state->signed_x_uses_split_u16
                ? "signed-split-u16" : "signed-packed")
            : (state->use_unit_factorized
                ? "unit-factor"
                : (state->use_fused_x ? "fused" : "cusparse")));
        const char *const sieved_y_backend = state->use_unit_active_scatter
            ? "unit-active-scatter"
            : (state->use_packed_dictionary
                ? "packed-dictionary"
                : (state->use_signed_factorized
                ? (state->signed_y_uses_combined
                    ? "signed-packed-combined" : "signed-packed")
                : (state->use_unit_factorized
                    ? "unit-csr-block"
                    : (state->use_fused_y ? "fused" : "cusparse"))));
        std::cout << "  sieved backends: x="
                  << sieved_x_backend << ", y=" << sieved_y_backend
                  << std::endl;
        if (trace_base_empty_rows) {
            const int base_empty_count =
                a_analysis[kSievedRowEmptyCount];
            const double base_empty_ratio = workspace->m > 0
                ? static_cast<double>(base_empty_count) / workspace->m
                : 0.0;
            std::cout << "  sieved base-row stats: iteration=" << iteration
                      << " rows=" << workspace->m
                      << " empty=" << base_empty_count
                      << " empty_ratio=" << base_empty_ratio
                      << " x_backend=" << sieved_x_backend
                      << " y_backend=" << sieved_y_backend
                      << std::endl;
        }
        if (state->use_signed_empty_row_batch) {
            std::cout << "  sieved signed empty-row batch: empty="
                      << state->signed_A_empty_count
                      << ", short_nonempty="
                      << state->signed_A_short_nonempty_count
                      << ", medium=" << state->signed_A_medium_count
                      << ", long=" << state->signed_A_long_count
                      << std::endl;
        }
        if (state->use_dictionary_empty_row_batch) {
            std::cout << "  sieved dictionary empty-row batch: empty="
                      << state->signed_A_empty_count
                      << ", short_nonempty="
                      << state->signed_A_short_nonempty_count
                      << ", medium=" << state->signed_A_medium_count
                      << ", long=" << state->signed_A_long_count
                      << std::endl;
        }
        if (state->use_cusparse_empty_row_batch) {
            std::cout << "  sieved cusparse empty-row candidate: empty="
                      << state->signed_A_empty_count
                      << ", short_nonempty="
                      << state->signed_A_short_nonempty_count
                      << ", warp=" << state->A_warp_count
                      << std::endl;
        }
    }

    if (state->use_unit_factorized) {
        allocate_device(
            &state->unit_AT_constraint_index, state->AT.numElements);
        if (state->AT.numElements > 0) {
            sieved_u16_indices_kernel<<<
                HPRLP_NUM_BLOCKS(state->AT.numElements), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->unit_AT_constraint_index, state->AT.colIndex,
                state->AT.numElements);
        }
    }
    if (state->use_signed_factorized) {
        if (state->signed_x_uses_split_u16) {
            allocate_device(
                &state->signed_AT_constraint_index,
                state->AT.numElements);
            allocate_device(
                &state->signed_AT_negative, state->AT.numElements);
            if (state->AT.numElements > 0) {
                pack_signed_split_u16_kernel<<<
                    HPRLP_NUM_BLOCKS(state->AT.numElements), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->signed_AT_constraint_index,
                    state->signed_AT_negative, state->AT.colIndex,
                    state->AT.value, state->AT.numElements);
            }
        } else if (state->signed_AT_uses_u16) {
            allocate_device(
                &state->signed_AT_entries_u16, state->AT.numElements);
            if (state->AT.numElements > 0) {
                pack_signed_entries_u16_kernel<<<
                    HPRLP_NUM_BLOCKS(state->AT.numElements), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->signed_AT_entries_u16, state->AT.colIndex,
                    state->AT.value, state->AT.numElements);
            }
        } else {
            allocate_device(
                &state->signed_AT_entries_u32, state->AT.numElements);
            if (state->AT.numElements > 0) {
                pack_signed_entries_u32_kernel<<<
                    HPRLP_NUM_BLOCKS(state->AT.numElements), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->signed_AT_entries_u32, state->AT.colIndex,
                    state->AT.value, state->AT.numElements);
            }
        }
        if (state->signed_A_uses_u16) {
            allocate_device(
                &state->signed_A_entries_u16, state->A.numElements);
            if (state->A.numElements > 0) {
                pack_signed_entries_u16_kernel<<<
                    HPRLP_NUM_BLOCKS(state->A.numElements), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->signed_A_entries_u16, state->A.colIndex,
                    state->A.value, state->A.numElements);
            }
        } else {
            allocate_device(
                &state->signed_A_entries_u32, state->A.numElements);
            if (state->A.numElements > 0) {
                pack_signed_entries_u32_kernel<<<
                    HPRLP_NUM_BLOCKS(state->A.numElements), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->signed_A_entries_u32, state->A.colIndex,
                    state->A.value, state->A.numElements);
            }
        }
    }
    if (state->use_packed_dictionary_x) {
        allocate_device(
            &state->dictionary_AT_entries_u32, state->AT.numElements);
        if (state->free_count > 0 && state->AT.numElements > 0) {
            copy_selected_packed_dictionary_rows_kernel<<<
                state->free_count, 256, 0, workspace->stream>>>(
                state->dictionary_AT_entries_u32, state->AT.rowPtr,
                state->free_to_original, workspace->AT->rowPtr,
                workspace->AT_dictionary_packed_u32,
                state->free_count);
        }
        if (state->use_fixed_degree_dictionary_x) {
            allocate_device(
                &state->dictionary_AT_entries_soa,
                state->AT.numElements);
            if (state->AT.numElements > 0) {
                repack_uniform_degree_dictionary_rows_soa_kernel<<<
                    HPRLP_NUM_BLOCKS(state->AT.numElements), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->dictionary_AT_entries_u32,
                    state->dictionary_AT_entries_soa,
                    state->free_count,
                    state->fixed_degree_dictionary_x_degree,
                    state->AT.numElements);
            }
        }
        if (state->use_packed_dictionary) {
            allocate_device(
                &state->dictionary_A_entries_u32, state->A.numElements);
            allocate_device(
                &state->dictionary_AT_to_A_code,
                workspace->coefficient_dictionary_size);
            build_dictionary_code_translation_kernel<<<
                HPRLP_NUM_BLOCKS(workspace->coefficient_dictionary_size),
                HPRLP_NUM_THREADS, 0, workspace->stream>>>(
                state->dictionary_AT_to_A_code,
                workspace->coefficient_dictionary,
                workspace->coefficient_dictionary_size,
                workspace->A_coefficient_dictionary,
                workspace->A_coefficient_dictionary_size);
            if (workspace->m > 0 && state->A.numElements > 0) {
                pack_sieved_dictionary_A_from_AT_kernel<<<
                    workspace->m, 256, 0, workspace->stream>>>(
                    state->dictionary_A_entries_u32, state->A.rowPtr,
                    state->A.colIndex, state->AT.rowPtr,
                    state->AT.colIndex, state->dictionary_AT_entries_u32,
                    state->dictionary_AT_to_A_code,
                    workspace->packed_dictionary_code_bits,
                    workspace->A_packed_dictionary_code_bits,
                    workspace->m);
            }
        }
    }
    if (state->use_unit_factorized || state->use_signed_factorized ||
        state->use_packed_dictionary_x) {
        allocate_device(
            &state->sieved_inverse_col_norm, state->free_count);
        if (state->free_count > 0) {
            gather_selected_values_kernel<<<
                HPRLP_NUM_BLOCKS(state->free_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->sieved_inverse_col_norm,
                workspace->inverse_col_norm,
                state->free_to_original, state->free_count);
        }
        if (state->use_unit_factorized || state->use_signed_factorized ||
            state->use_packed_dictionary) {
            allocate_device(
                &state->sieved_scaled_x_hat, state->free_count);
        }
    }
    allocate_device(&state->x, state->free_count);
    allocate_device(&state->x_bar, state->free_count);
    allocate_device(&state->x_hat, state->free_count);
    allocate_device(&state->last_x, state->free_count);
    allocate_device(&state->lower, state->free_count);
    allocate_device(&state->upper, state->free_count);
    allocate_device(&state->objective, state->free_count);
    allocate_device(&state->bound_type, state->free_count);
    if (sieved_uses_cusparse_x(state) ||
        autotune_generic_sieved_backends) {
        allocate_device(&state->ATy, state->free_count);
    }
    if (sieved_uses_generic_y(state) || state->use_unit_active_scatter ||
        autotune_generic_sieved_backends) {
        allocate_device(&state->Ax, workspace->m);
    }
    if (state->free_count > 0) {
        gather_sieved_state_kernel<<<
            HPRLP_NUM_BLOCKS(state->free_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            state->x, state->x_bar, state->x_hat, state->last_x,
            state->lower, state->upper, state->objective,
            state->bound_type, workspace->x, workspace->x_bar,
            workspace->x_hat,
            workspace->last_x, workspace->l, workspace->u, workspace->c,
            workspace->x_bound_type, state->free_to_original,
            state->free_count);
    }
    compute_fixed_shift(workspace, state);
    scatter_fixed_bounds_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        workspace->x, workspace->x_bar, workspace->x_hat,
        workspace->last_x, workspace->l, workspace->u,
        state->x_bar_mask, workspace->n);
    const auto compressed_autotune_started =
        std::chrono::steady_clock::now();
    prepare_sieved_spmv(
        workspace, state, autotune_generic_sieved_backends);
    if (autotune_generic_sieved_backends) {
        prepare_sieved_nonempty_cusparse_y(workspace, state, true);
        autotune_sieved_compressed_backends(
            workspace, state, parameters, iteration);
        // Candidate calls must not share cuSPARSE descriptor/preprocess state
        // with the production graph. Recreate only the selected directions.
        destroy_sieved_nonempty_cusparse_y(state);
        destroy_spmv(&state->spmv_A, &state->spmv_AT);
        prepare_sieved_spmv(workspace, state);
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        const double isolated_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() -
            compressed_autotune_started).count();
        state->profile_backend_autotune.calls += 1;
        state->profile_backend_autotune.seconds += isolated_seconds;
        std::cout << "  sieved compressed autotune isolated_total_ms="
                  << std::fixed << std::setprecision(3)
                  << isolated_seconds * 1000.0
                  << " (candidate and production descriptors included)"
                  << std::defaultfloat << std::setprecision(2)
                  << std::endl;
    } else if (!workspace->sieved_backend_autotune_done) {
        workspace->sieved_use_fused_x = state->use_fused_x;
        workspace->sieved_use_fused_y = state->use_fused_y;
        workspace->sieved_backend_autotune_done = true;
        state->defer_empty_rows_selected = false;
        const char *const reason = parameters != nullptr &&
                parameters->CUSPARSE_spmv
            ? "forced-cusparse"
            : (sieved_compressed_autotune_enabled()
                ? "inherited-specialized" : "disabled");
        std::cout << "  sieved compressed autotune skipped: reason="
                  << reason << ", x="
                  << (state->use_fused_x ? "fused" : "inherited")
                  << ", y="
                  << (state->use_fused_y ? "fused" : "inherited")
                  << std::endl;
    }
    prepare_sieved_nonempty_cusparse_y(workspace, state);
    if (state->defer_empty_rows_to_observation) {
        state->deferred_empty_halpern_capacity = std::max(
            parameters != nullptr ? parameters->check_iter : 0,
            HPRLP_NORMAL_GRAPH_BATCH_SIZE);
        allocate_device(
            &state->deferred_empty_halpern_factors,
            2 * static_cast<std::size_t>(
                state->deferred_empty_halpern_capacity));
        if (state->profile_enabled) {
            std::cout
                << "  sieved empty rows deferred to observation: rows="
                << state->signed_A_empty_count
                << " factor_capacity="
                << state->deferred_empty_halpern_capacity << std::endl;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->rebuilds += 1;
    state->built = true;
    state->last_rebuild_iteration = iteration;
    state->last_free_columns = state->free_count;
    if (hprlp_sparse_has_64bit_offsets(workspace->AT)) {
        std::cout << "  sieved adaptive CSR: source_nnz="
                  << workspace->A->numElements
                  << " sieved_nnz=" << state->AT.numElements
                  << " offset_bits=32 backend="
                  << (parameters != nullptr && parameters->CUSPARSE_spmv
                          ? "cusparse" : "profiled-32")
                  << std::endl;
    }
    // Use the reference's single support representation only for the generic
    // sieved families. Wide sources and encoded specialized operators keep
    // their existing storage, dispatch and fallback contracts.
    state->use_unified_support = state->sieving_epoch_started &&
        !hprlp_sparse_has_64bit_offsets(workspace->AT) &&
        !state->use_unit_factorized && !state->use_signed_factorized &&
        !state->use_packed_dictionary_x;
    if (state->use_unified_support) {
        state->unified_column_capacity = state->base_count;
        state->unified_nnz_capacity = static_cast<int>(state->AT.numElements);
        state->unified_nnz_at_repack = state->AT.numElements;
        state->unified_metadata_count = state->base_count;
        state->unified_anchor_pending = false;
    }
    if (parameters != nullptr && parameters->autotune_verbose) {
        std::cout << "  sieved build: iteration=" << iteration
                  << ", free=" << state->base_count
                  << ", nnz=" << state->base_sieved_nnz << std::endl;
    }
    state->build_time += std::chrono::duration<HPRLP_FLOAT>(
        std::chrono::steady_clock::now() - start).count();
    return true;
}
