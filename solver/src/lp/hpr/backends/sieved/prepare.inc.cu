// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Scaled input caches, cuSPARSE plans and nonempty-row metadata.

void refresh_sieved_factor_scaled_y(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_sieved_matrix_state *state) {
    if (workspace == nullptr || state == nullptr ||
        (!state->use_unit_factorized && !state->use_signed_factorized &&
         !state->use_packed_dictionary_x) ||
        workspace->m <= 0) {
        return;
    }
    vector_dot_product_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
        workspace->y, workspace->inverse_row_norm,
        workspace->unit_scaled_y, workspace->m, false);
}

void refresh_sieved_factor_scaled_x_hat(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_sieved_matrix_state *state) {
    if (workspace == nullptr || state == nullptr ||
        (!state->use_unit_factorized && !state->use_signed_factorized &&
         !state->use_packed_dictionary) ||
        state->base_count <= 0 || state->sieved_scaled_x_hat == nullptr) {
        return;
    }
    vector_dot_product_kernel<<<
        HPRLP_NUM_BLOCKS(state->base_count), HPRLP_NUM_THREADS, 0,
        workspace->stream>>>(
        state->x_hat, state->sieved_inverse_col_norm,
        state->sieved_scaled_x_hat, state->base_count, false);
}

bool sieved_uses_cusparse_x(const HPRLP_sieved_matrix_state *state) {
    return state != nullptr && state->base_count > 0 &&
        !state->use_packed_dictionary_x &&
        !state->use_signed_factorized &&
        !state->use_unit_factorized && !state->use_fused_x;
}

bool sieved_uses_generic_y(const HPRLP_sieved_matrix_state *state) {
    return state != nullptr && !state->use_packed_dictionary &&
        !state->use_signed_factorized &&
        !state->use_unit_factorized && !state->use_fused_y;
}

void prepare_sieved_spmv(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool prepare_all_candidates = false) {
    if (state->base_count <= 0) return;
    const bool prepare_a = prepare_all_candidates ||
        sieved_uses_generic_y(state);
    const bool prepare_at = prepare_all_candidates ||
        sieved_uses_cusparse_x(state);
    if (!prepare_a && !prepare_at) return;

    CUSPARSE_spmvop_A &a = state->spmv_A;
    CUSPARSE_spmvop_AT &at = state->spmv_AT;
    check_cusparse(cusparseCreate(&a.cusparseHandle),
                   "cusparseCreate sieved");
    // destroy_spmv owns the shared handle through spmv_AT.  Preserve that
    // ownership even when only one matrix direction needs cuSPARSE.
    at.cusparseHandle = a.cusparseHandle;
    check_cusparse(cusparseSetStream(a.cusparseHandle, workspace->stream),
                   "cusparseSetStream sieved");
    a.alpha = 1.0;
    a.beta = 0.0;
    at.alpha = 1.0;
    at.beta = 0.0;
    a.computeType = CUDA_R_64F;
    at.computeType = CUDA_R_64F;

    if (prepare_a) {
        check_cusparse(cusparseCreateDnVec(
            &a.x_bar_cusparseDescr, state->base_count, state->x_bar,
            CUDA_R_64F), "create sieved xbar");
        check_cusparse(cusparseCreateDnVec(
            &a.x_hat_cusparseDescr, state->base_count, state->x_hat,
            CUDA_R_64F), "create sieved xhat");
        check_cusparse(cusparseCreateDnVec(
            &a.x_temp_cusparseDescr, state->base_count, state->x,
            CUDA_R_64F), "create sieved xtemp");
        check_cusparse(cusparseCreateDnVec(
            &a.Ax_cusparseDescr, workspace->m, state->Ax,
            CUDA_R_64F), "create sieved Ax");
        check_cusparse(cusparseCreateCsr(
            &a.A_cusparseDescr, state->A.row, state->A.col,
            state->A.numElements, hprlp_sparse_row_offsets(&state->A),
            hprlp_sparse_column_indices(&state->A), state->A.value,
            hprlp_sparse_has_64bit_offsets(&state->A)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            hprlp_sparse_has_64bit_column_indices(&state->A)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "create sieved A");
        check_cusparse(hprlp_prepare_spmvop(
            a.cusparseHandle, a.A_cusparseDescr, a.x_hat_cusparseDescr,
            a.Ax_cusparseDescr, a.Ax_cusparseDescr, a.computeType,
            &a.operation), "prepare sieved A SpMVOp");
    }
    if (prepare_at) {
        check_cusparse(cusparseCreateDnVec(
            &at.y_bar_cusparseDescr, workspace->m, workspace->y_bar,
            CUDA_R_64F), "create sieved ybar");
        check_cusparse(cusparseCreateDnVec(
            &at.y_cusparseDescr, workspace->m, workspace->y,
            CUDA_R_64F), "create sieved y");
        check_cusparse(cusparseCreateDnVec(
            &at.ATy_cusparseDescr, state->base_count, state->ATy,
            CUDA_R_64F), "create sieved ATy");
        check_cusparse(cusparseCreateCsr(
            &at.AT_cusparseDescr, state->AT.row, state->AT.col,
            state->AT.numElements, hprlp_sparse_row_offsets(&state->AT),
            hprlp_sparse_column_indices(&state->AT), state->AT.value,
            hprlp_sparse_has_64bit_offsets(&state->AT)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            hprlp_sparse_has_64bit_column_indices(&state->AT)
                ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
            CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "create sieved AT");
        check_cusparse(hprlp_prepare_spmvop(
            at.cusparseHandle, at.AT_cusparseDescr,
            at.y_cusparseDescr, at.ATy_cusparseDescr,
            at.ATy_cusparseDescr, at.computeType, &at.operation),
            "prepare sieved AT SpMVOp");
    }
}

bool sieved_compressed_autotune_enabled() {
    const char *value =
        std::getenv("HPRLP_USE_SIEVED_COMPRESSED_AUTOTUNE");
    if (value == nullptr) {
        return constants::DEFAULT_USE_SIEVED_COMPRESSED_AUTOTUNE;
    }
    const std::string setting(value);
    return setting != "0" && setting != "false" && setting != "FALSE" &&
        setting != "no" && setting != "NO";
}

bool sieved_defer_empty_rows_enabled() {
    const char *value =
        std::getenv("HPRLP_DEFER_SIEVED_EMPTY_ROWS_TO_CHECK");
    if (value == nullptr) {
        return constants::DEFAULT_DEFER_SIEVED_EMPTY_ROWS_TO_CHECK;
    }
    const std::string setting(value);
    return setting != "0" && setting != "false" && setting != "FALSE" &&
        setting != "no" && setting != "NO";
}

void autotune_sieved_compressed_backends(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters,
    int iteration);

bool sieved_nonempty_cusparse_solve_requested() {
    const char *value =
        std::getenv("HPRLP_USE_SIEVED_NONEMPTY_CUSPARSE");
    if (value == nullptr) {
        return constants::DEFAULT_USE_SIEVED_NONEMPTY_CUSPARSE;
    }
    const std::string setting(value);
    return setting == "1" || setting == "true" || setting == "TRUE" ||
           setting == "yes" || setting == "YES";
}

#include "../../../kernels/sieving/nonempty_rows.inc.cu"
int build_nonempty_row_metadata_gpu(
    const int *row_ptr, int row_count, int nonzero_count,
    bool build_inverse, int **original_to_nonempty,
    int **nonempty_to_original, int **nonempty_row_ptr,
    cudaStream_t stream) {
    int *flags = nullptr;
    int *prefix = nullptr;
    int *count_device = nullptr;
    allocate_device(&flags, row_count);
    allocate_device(&prefix, row_count);
    allocate_device(&count_device, 1);
    if (row_count > 0) {
        mark_nonempty_row_flags_kernel<<<
            HPRLP_NUM_BLOCKS(row_count), HPRLP_NUM_THREADS, 0, stream>>>(
                row_ptr, flags, row_count);
    }
    std::size_t scan_bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        nullptr, scan_bytes, flags, prefix, row_count, stream));
    void *scan_temp = nullptr;
    if (scan_bytes > 0) CUDA_CHECK(hprlp_device_malloc_capacity(&scan_temp, scan_bytes));
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
        scan_temp, scan_bytes, flags, prefix, row_count, stream));
    finalize_nonempty_row_count_kernel<<<1, 1, 0, stream>>>(
        flags, prefix, row_count, count_device);
    int nonempty_count = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &nonempty_count, count_device, sizeof(int),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    allocate_device(original_to_nonempty, row_count);
    allocate_device(
        nonempty_row_ptr, static_cast<std::size_t>(nonempty_count) + 1);
    if (build_inverse) {
        allocate_device(nonempty_to_original, nonempty_count);
    } else {
        *nonempty_to_original = nullptr;
    }
    if (row_count > 0) {
        scatter_nonempty_row_metadata_kernel<<<
            HPRLP_NUM_BLOCKS(row_count), HPRLP_NUM_THREADS, 0, stream>>>(
                row_ptr, flags, prefix, *original_to_nonempty,
                *nonempty_to_original, *nonempty_row_ptr, row_count,
                nonzero_count, nonempty_count);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(scan_temp);
    cudaFree(count_device);
    cudaFree(prefix);
    cudaFree(flags);
    return nonempty_count;
}

#include "../../sieving/detail/diagnostics/vector_compare.inc.cu"
void prepare_sieved_nonempty_cusparse_y(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool allow_autotune_candidate = false) {
    if (workspace == nullptr || state == nullptr ||
        !sieved_nonempty_cusparse_solve_requested()) {
        return;
    }
    const bool generic_y_candidate =
        !state->use_packed_dictionary &&
        !state->use_signed_factorized &&
        !state->use_unit_factorized;
    if ((!sieved_uses_generic_y(state) &&
         !(allow_autotune_candidate && generic_y_candidate)) ||
        state->base_count <= 0 ||
        state->spmv_A.cusparseHandle == nullptr) {
        return;
    }
    if (!allow_autotune_candidate &&
        !state->defer_empty_rows_selected) {
        state->defer_empty_rows_to_observation = false;
    }

    const bool needs_nonempty_to_original =
        state->defer_empty_rows_to_observation;
    state->nonempty_A_count = build_nonempty_row_metadata_gpu(
        state->A.rowPtr, workspace->m, state->A.numElements,
        needs_nonempty_to_original, &state->original_to_nonempty_A,
        &state->nonempty_to_original_A, &state->nonempty_A_row_ptr,
        workspace->stream);
    allocate_device(&state->nonempty_Ax, state->nonempty_A_count);

    CUSPARSE_spmvop_A &full = state->spmv_A;
    check_cusparse(cusparseCreateCsr(
        &state->nonempty_A_descr, state->nonempty_A_count, state->A.col,
        state->A.numElements, state->nonempty_A_row_ptr,
        state->A.colIndex, state->A.value, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
        "create production nonempty sieved A");
    check_cusparse(cusparseCreateDnVec(
        &state->nonempty_x_hat_descr, state->base_count, state->x_hat,
        CUDA_R_64F), "create production nonempty sieved xhat");
    check_cusparse(cusparseCreateDnVec(
        &state->nonempty_Ax_descr, state->nonempty_A_count,
        state->nonempty_Ax, CUDA_R_64F),
        "create production nonempty sieved Ax");
    check_cusparse(hprlp_prepare_spmvop(
        full.cusparseHandle, state->nonempty_A_descr,
        state->nonempty_x_hat_descr, state->nonempty_Ax_descr,
        state->nonempty_Ax_descr, full.computeType,
        &state->nonempty_A_operation),
        "prepare production nonempty sieved A SpMVOp");
    state->use_nonempty_cusparse_y = true;
    if (!allow_autotune_candidate && state->profile_enabled) {
        std::cout << "  sieved nonempty cuSPARSE Y: rows="
                  << state->nonempty_A_count << "/" << workspace->m
                  << std::endl;
    }
}

void prepare_parallel_delta_cusparse_y(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (!state->use_nonempty_cusparse_y ||
        state->delta_count < kSievedParallelDeltaMinimumColumns ||
        state->delta_nnz < kSievedParallelDeltaMinimumNnz) {
        return;
    }

    allocate_device(&state->parallel_delta_input, state->delta_count);
    allocate_device(&state->parallel_delta_ax, workspace->m);
    CUSPARSE_spmvop_A &full = state->spmv_A;
    check_cusparse(cusparseCreateCsr(
        &state->parallel_delta_A_descr, workspace->m,
        state->delta_count, state->delta_nnz, state->delta_A.rowPtr,
        state->delta_A.colIndex, state->delta_A.value,
        CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F),
        "create sieved parallel delta A");
    check_cusparse(cusparseCreateDnVec(
        &state->parallel_delta_input_descr, state->delta_count,
        state->parallel_delta_input, CUDA_R_64F),
        "create sieved parallel delta input");
    check_cusparse(cusparseCreateDnVec(
        &state->parallel_delta_ax_descr, workspace->m,
        state->parallel_delta_ax, CUDA_R_64F),
        "create sieved parallel delta Ax");
    check_cusparse(hprlp_prepare_spmvop(
        full.cusparseHandle, state->parallel_delta_A_descr,
        state->parallel_delta_input_descr,
        state->parallel_delta_ax_descr,
        state->parallel_delta_ax_descr, full.computeType,
        &state->parallel_delta_operation),
        "prepare sieved parallel delta A SpMVOp");
    state->use_parallel_delta_cusparse_y = true;
    std::cout << "  sieved parallel delta cuSPARSE Y: columns="
              << state->delta_count << ", nnz=" << state->delta_nnz
              << std::endl;
}
