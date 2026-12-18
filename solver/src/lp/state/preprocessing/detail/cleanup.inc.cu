// Normal cleanup retains checked errors. Exception cleanup attempts every
// allocation and preserves the original exception, including VMM allocations.
#include <cstdio>
static void check_cleanup_cuda(cudaError_t status, bool best_effort) {
    if (!best_effort) { CUDA_CHECK(status); }
    else if (status != cudaSuccess)
        std::fprintf(stderr, "[warning] CUDA cleanup: %s\n", cudaGetErrorString(status));
}
static auto device_releaser(bool best_effort) {
    return [best_effort](auto *&pointer) {
        if (!best_effort) { free_device_allocation(pointer); return; }
        if (!pointer) return;
        const cudaError_t status = hprlp_device_free(pointer);
        pointer = nullptr;
        check_cleanup_cuda(status, true);
    };
}

static void free_workspace_impl(HPRLP_workspace_gpu *workspace, bool best_effort,
                                bool retain_solution = false) {
    /*
     * Free all GPU memory allocated in allocate_memory and prepare_spmv.
     * This prevents memory leaks. Note: When called from Python ctypes, the
     * process may still segfault during Python interpreter shutdown due to
     * CUDA/ctypes interaction, but this is harmless (happens after results returned).
    */
    if (!workspace) return;
    auto release_allocation = device_releaser(best_effort);

    // All objects below may still be referenced by work queued on this stream.
    // Drain it before destroying descriptors, graphs, handles, or VMM-backed
    // allocations.
    if (workspace->stream) {
        check_cleanup_cuda(cudaStreamSynchronize(workspace->stream), best_effort);
    }
    // Destroy cuBLAS handles FIRST (before freeing vectors they might reference)
    if (workspace->cublasHandle_device) {
        cublasDestroy(workspace->cublasHandle_device);
        workspace->cublasHandle_device = nullptr;
    }
    if (!retain_solution && workspace->cublasHandle) {
        cublasDestroy(workspace->cublasHandle);
        workspace->cublasHandle = nullptr;
    }

    // Free reduction scalar staging buffers
    if (workspace->reduction_scalars) {
        cudaFree(workspace->reduction_scalars);
        workspace->reduction_scalars = nullptr;
    }
    if (workspace->reduction_scalars_host) {
        cudaFreeHost(workspace->reduction_scalars_host);
        workspace->reduction_scalars_host = nullptr;
    }

    // Destroy SpMVOp plans before their matrix/vector descriptors and shared
    // cuSPARSE handle.
    cusparseHandle_t spmvop_handle = workspace->spmv_AT
        ? workspace->spmv_AT->cusparseHandle
        : (workspace->spmv_A ? workspace->spmv_A->cusparseHandle : nullptr);

    // Destroy CUSPARSE descriptors BEFORE freeing the underlying memory
    // Free CUSPARSE resources for AT matrix operations
    if (workspace->spmv_AT) {
        hprlp_destroy_spmvop(&workspace->spmv_AT->operation);
        if (workspace->spmv_AT->y_bar_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_AT->y_bar_cusparseDescr);
        if (workspace->spmv_AT->y_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_AT->y_cusparseDescr);
        if (workspace->spmv_AT->ATy_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_AT->ATy_cusparseDescr);
        if (workspace->spmv_AT->AT_cusparseDescr) cusparseDestroySpMat(workspace->spmv_AT->AT_cusparseDescr);
        delete workspace->spmv_AT;
        workspace->spmv_AT = nullptr;
    }

    // Free CUSPARSE resources for A matrix operations
    if (workspace->spmv_A) {
        hprlp_destroy_spmvop(&workspace->spmv_A->unit_operation);
        hprlp_destroy_spmvop(&workspace->spmv_A->operation);
        if (workspace->spmv_A->unit_x_hat_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_A->unit_x_hat_cusparseDescr);
        if (workspace->spmv_A->unit_A_cusparseDescr) cusparseDestroySpMat(workspace->spmv_A->unit_A_cusparseDescr);
        if (workspace->spmv_A->x_bar_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_A->x_bar_cusparseDescr);
        if (workspace->spmv_A->x_hat_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_A->x_hat_cusparseDescr);
        if (workspace->spmv_A->x_temp_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_A->x_temp_cusparseDescr);
        if (workspace->spmv_A->Ax_cusparseDescr) cusparseDestroyDnVec(workspace->spmv_A->Ax_cusparseDescr);
        if (workspace->spmv_A->A_cusparseDescr) cusparseDestroySpMat(workspace->spmv_A->A_cusparseDescr);
        delete workspace->spmv_A;
        workspace->spmv_A = nullptr;
    }
    if (spmvop_handle) {
        cusparseDestroy(spmvop_handle);
    }

    // Destroy CUDA Graph resources
    if (workspace->graph_exec) {
        cudaGraphExecDestroy(workspace->graph_exec);
        workspace->graph_exec = nullptr;
    }
    if (workspace->graph) {
        cudaGraphDestroy(workspace->graph);
        workspace->graph = nullptr;
    }
    if (workspace->graph_exec_batch) {
        cudaGraphExecDestroy(workspace->graph_exec_batch);
        workspace->graph_exec_batch = nullptr;
    }
    if (workspace->graph_batch) {
        cudaGraphDestroy(workspace->graph_batch);
        workspace->graph_batch = nullptr;
    }
    if (workspace->check_graph_exec) {
        cudaGraphExecDestroy(workspace->check_graph_exec);
        workspace->check_graph_exec = nullptr;
    }
    if (workspace->check_graph) {
        cudaGraphDestroy(workspace->check_graph);
        workspace->check_graph = nullptr;
    }
    // Free Halpern runtime parameter buffers
    if (workspace->Halpern_params) {
        cudaFree(workspace->Halpern_params);
        workspace->Halpern_params = nullptr;
    }
    if (workspace->halpern_inner) {
        cudaFree(workspace->halpern_inner);
        workspace->halpern_inner = nullptr;
    }
    if (workspace->halpern_factors) {
        cudaFree(workspace->halpern_factors);
        workspace->halpern_factors = nullptr;
    }
    if (workspace->halpern_factor_batch) {
        cudaFree(workspace->halpern_factor_batch);
        workspace->halpern_factor_batch = nullptr;
    }
    if (workspace->iter_params_host) {
        cudaFreeHost(workspace->iter_params_host);
        workspace->iter_params_host = nullptr;
    }
    if (workspace->halpern_inner_host) {
        cudaFreeHost(workspace->halpern_inner_host);
        workspace->halpern_inner_host = nullptr;
    }
    if (workspace->halpern_factors_host) {
        cudaFreeHost(workspace->halpern_factors_host);
        workspace->halpern_factors_host = nullptr;
    }

    release_allocation(workspace->x_bound_type);
    release_allocation(workspace->y_bound_type);
    release_allocation(workspace->A_rows_short);
    release_allocation(workspace->A_rows_medium);
    release_allocation(workspace->A_rows_long);
    release_allocation(workspace->segmented_A_rows);
    release_allocation(workspace->segmented_A_row_tile_ptr);
    release_allocation(workspace->segmented_A_tile_begin);
    release_allocation(workspace->segmented_A_tile_end);
    release_allocation(workspace->segmented_A_fallback_long_rows);
    release_allocation(workspace->segmented_A_partials);
    release_allocation(workspace->segmented_AT_rows);
    release_allocation(workspace->segmented_AT_row_tile_ptr);
    release_allocation(workspace->segmented_AT_tile_begin);
    release_allocation(workspace->segmented_AT_tile_end);
    release_allocation(workspace->segmented_AT_fallback_long_rows);
    release_allocation(workspace->segmented_AT_partials);
    release_allocation(
        workspace->fixed_degree_A_plan.fallback_short_rows);
    release_allocation(
        workspace->fixed_degree_A_plan.fallback_warp_rows);
    release_allocation(
        workspace->fixed_degree_A_plan.fallback_block_rows);
    release_allocation(
        workspace->fixed_degree_AT_plan.fallback_short_rows);
    release_allocation(
        workspace->fixed_degree_AT_plan.fallback_warp_rows);
    release_allocation(
        workspace->fixed_degree_AT_plan.fallback_block_rows);
    for (int run_index = 0;
         run_index < workspace->fixed_degree_A_plan.run_count;
         ++run_index) {
        release_allocation(
            workspace->fixed_degree_A_plan.runs[run_index]
                .packed_entries_soa);
    }
    for (int run_index = 0;
         run_index < workspace->fixed_degree_AT_plan.run_count;
         ++run_index) {
        release_allocation(
            workspace->fixed_degree_AT_plan.runs[run_index]
                .packed_entries_soa);
    }
    release_allocation(workspace->AT_rows_short);
    release_allocation(workspace->AT_rows_medium);
    release_allocation(workspace->AT_rows_long);
    release_allocation(workspace->unit_AT_col_index_u16);
    release_allocation(workspace->A_col_index_u16);
    release_allocation(workspace->inverse_row_norm);
    release_allocation(workspace->inverse_col_norm);
    release_allocation(workspace->unit_scaled_y);
    release_allocation(workspace->unit_A_values);
    release_allocation(workspace->unit_scaled_x_hat);
    release_allocation(workspace->factorized_stencil_dense_partials);
    release_allocation(workspace->factorized_stencil_dense_counter);
    release_allocation(workspace->factorized_x_static_codes);
    release_allocation(workspace->factorized_y_static_codes);
    release_allocation(workspace->factorized_x_static_records);
    release_allocation(workspace->factorized_y_static_records);
    release_allocation(workspace->unit_scaled_x_zero_bits);
    release_allocation(workspace->unit_scaled_x_positive_zero_count);
    release_allocation(workspace->unit_scaled_x_hat_nonzero);
    release_allocation(workspace->signed_xhat_positive_zero_count);
    if (workspace->signed_xhat_positive_zero_count_host) {
        cudaFreeHost(workspace->signed_xhat_positive_zero_count_host);
        workspace->signed_xhat_positive_zero_count_host = nullptr;
    }
    workspace->unit_operator_x_ready = false;
    workspace->unit_operator_y_ready = false;
    workspace->signed_unit_operator_ready = false;
    workspace->signed_state_plan_ready = false;
    workspace->signed_state_specialization_enabled = false;
    workspace->signed_x_zero_objective_run_begin = 0;
    workspace->signed_x_zero_objective_run_count = 0;
    workspace->signed_y_upper_zero_run_begin = 0;
    workspace->signed_y_upper_zero_run_count = 0;
    workspace->signed_zero_skip_monitor_enabled = false;
    workspace->signed_zero_skip_enabled = false;
    workspace->unit_coltile_ready = false;
    workspace->max_A_row_nnz = 0;
    workspace->max_AT_row_nnz = 0;
    workspace->segmented_A_ready = false;
    workspace->segmented_A_threshold = 0;
    workspace->segmented_A_tile_entries = 0;
    workspace->segmented_A_threads = 0;
    workspace->segmented_A_row_count = 0;
    workspace->segmented_A_tile_count = 0;
    workspace->segmented_A_fallback_long_count = 0;
    workspace->segmented_A_nnz = 0;
    workspace->segmented_AT_ready = false;
    workspace->segmented_AT_threshold = 0;
    workspace->segmented_AT_tile_entries = 0;
    workspace->segmented_AT_threads = 0;
    workspace->segmented_AT_row_count = 0;
    workspace->segmented_AT_tile_count = 0;
    workspace->segmented_AT_fallback_long_count = 0;
    workspace->segmented_AT_nnz = 0;
    workspace->fixed_degree_A_plan = HPRLPFixedDegreeRunPlan{};
    workspace->fixed_degree_AT_plan = HPRLPFixedDegreeRunPlan{};
    workspace->uniform_unit_sign = 0;
    workspace->dictionary_operator_x_ready = false;
    workspace->dictionary_operator_y_ready = false;
    workspace->structured_operator_ready = false;
    workspace->factorized_static_records_ready = false;
    workspace->factorized_last_block_enabled = false;
    workspace->factorized_x_static_record_count = 0;
    workspace->factorized_y_static_record_count = 0;
    workspace->row_template_operator_ready = false;
    workspace->affine_block_operator_ready = false;
    workspace->windowed_stencil_operator_ready = false;
    workspace->windowed_stencil_shape = HPRLPWindowedStencilShape{};
    workspace->windowed_stencil_state_ready = false;
    workspace->windowed_observation_first_bound_type = 0;
    workspace->windowed_observation_second_bound_type = 0;
    workspace->grid_slack_laplacian_operator_ready = false;
    workspace->grid_slack_laplacian_shape =
        HPRLPGridSlackLaplacianShape{};
    workspace->structured_operator = nullptr;
    workspace->row_template_operator = nullptr;
    workspace->affine_block_operator = nullptr;
    workspace->unit_coltile = nullptr;
    workspace->signed_unit_operator = nullptr;
    workspace->factor_row_norm = nullptr;
    workspace->factor_col_norm = nullptr;
    workspace->x_backend = HPRLPXBackend::ScaledCusparse;
    workspace->y_backend = HPRLPYBackend::ScaledCusparse;
    workspace->sieved_use_fused_x = false;
    workspace->sieved_use_fused_y = false;
    workspace->sieved_backend_autotune_done = false;

    // NOW free device vectors (after descriptors are destroyed)
    release_allocation(workspace->x);
    release_allocation(workspace->last_x);
    release_allocation(workspace->x_temp);
    release_allocation(workspace->x_hat);
    release_allocation(workspace->y);
    release_allocation(workspace->last_y);
    release_allocation(workspace->y_temp);
    release_allocation(workspace->y_hat);
    release_allocation(workspace->y_obj);
    release_allocation(workspace->Rd);
    release_allocation(workspace->Rp);
    release_allocation(workspace->ATy);
    release_allocation(workspace->Ax);

    if (!retain_solution) {
        release_allocation(workspace->x_bar);
        release_allocation(workspace->y_bar);
        release_allocation(workspace->z_bar);
        if (workspace->stream) {
            check_cleanup_cuda(cudaStreamDestroy(workspace->stream), best_effort);
            workspace->stream = nullptr;
        }
    }
    // Note: A, AT, AL, AU, c, l, u are just pointers to lp_info_gpu data.
    // They should NOT be freed here - they will be freed in free_lp_info().
}


static void free_lp_info_impl(LP_info_gpu *lp_info, bool best_effort) {
    /*
     * Free GPU memory allocated in copy_lpinfo_to_device.
     */
    if (!lp_info) return;
    auto release_allocation = device_releaser(best_effort);

    // Free sparse matrices A and AT
    if (lp_info->A) {
        release_allocation(lp_info->A->rowPtr);
        release_allocation(lp_info->A->rowPtr64);
        release_allocation(lp_info->A->colIndex);
        release_allocation(lp_info->A->colIndex64);
        release_allocation(lp_info->A->value);
        delete lp_info->A;
        lp_info->A = nullptr;
    }

    if (lp_info->AT) {
        release_allocation(lp_info->AT->rowPtr);
        release_allocation(lp_info->AT->rowPtr64);
        release_allocation(lp_info->AT->colIndex);
        release_allocation(lp_info->AT->colIndex64);
        release_allocation(lp_info->AT->value);
        delete lp_info->AT;
        lp_info->AT = nullptr;
    }

    if (lp_info->structured_operator) {
        HPRLP_structured_operator_gpu *op = lp_info->structured_operator;
        release_allocation(op->dense_rows);
        release_allocation(op->dense_cols);
        release_allocation(op->dense_local_cols);
        release_allocation(op->dense_A_values_u16);
        release_allocation(op->dense_AT_values_u16);
        release_allocation(op->sparse_rows);
        release_allocation(op->sparse_col0);
        release_allocation(op->sparse_col1);
        release_allocation(op->sparse_second_sign);
        release_allocation(op->short_AT_output_cols);
        release_allocation(op->short_AT_row_ptr);
        release_allocation(op->short_AT_rows);
        release_allocation(op->short_AT_values_u16);
        delete op;
        lp_info->structured_operator = nullptr;
    }

    if (lp_info->row_template_operator) {
        HPRLP_row_template_operator_gpu *op =
            lp_info->row_template_operator;
        release_allocation(op->A.row_template_ids);
        release_allocation(op->A.row_bases);
        release_allocation(op->A.template_ptr);
        release_allocation(op->A.template_offsets);
        release_allocation(op->A.template_values);
        release_allocation(op->A.fallback_short_rows);
        release_allocation(op->A.fallback_warp_rows);
        release_allocation(op->A.fallback_block_rows);
        release_allocation(op->A.fallback_row_ptr);
        release_allocation(op->A.fallback_col_indices);
        release_allocation(op->A.fallback_values);
        release_allocation(op->AT.row_template_ids);
        release_allocation(op->AT.row_bases);
        release_allocation(op->AT.template_ptr);
        release_allocation(op->AT.template_offsets);
        release_allocation(op->AT.template_values);
        release_allocation(op->AT.fallback_short_rows);
        release_allocation(op->AT.fallback_warp_rows);
        release_allocation(op->AT.fallback_block_rows);
        release_allocation(op->AT.fallback_row_ptr);
        release_allocation(op->AT.fallback_col_indices);
        release_allocation(op->AT.fallback_values);
        delete op;
        lp_info->row_template_operator = nullptr;
    }

    if (lp_info->affine_block_operator) {
        HPRLP_affine_block_operator_gpu *op =
            lp_info->affine_block_operator;
        for (auto *matrix : {&op->A, &op->AT}) {
            release_allocation(matrix->block_row_begin);
            release_allocation(matrix->block_row_count);
            release_allocation(matrix->block_entry_ptr);
            release_allocation(matrix->entry_base_columns);
            release_allocation(matrix->entry_column_strides);
            release_allocation(matrix->entry_values);
            release_allocation(matrix->fallback_short_rows);
            release_allocation(matrix->fallback_warp_rows);
            release_allocation(matrix->fallback_block_rows);
            release_allocation(matrix->fallback_row_ptr);
            release_allocation(matrix->fallback_col_indices);
            release_allocation(matrix->fallback_values);
        }
        delete op;
        lp_info->affine_block_operator = nullptr;
    }

    if (lp_info->unit_coltile) {
        HPRLP_unit_coltile_gpu *op = lp_info->unit_coltile;
        release_allocation(op->row_tile_offsets);
        release_allocation(op->local_cols);
        delete op;
        lp_info->unit_coltile = nullptr;
    }

    if (lp_info->signed_unit_operator) {
        HPRLP_signed_unit_operator_gpu *op =
            lp_info->signed_unit_operator;
        release_allocation(op->A_entries_u16);
        release_allocation(op->A_entries_u32);
        release_allocation(op->AT_entries_u16);
        release_allocation(op->AT_entries_u32);
        release_allocation(op->A_split_indices_u16);
        release_allocation(op->A_split_negative_u8);
        release_allocation(op->AT_split_indices_u16);
        release_allocation(op->AT_split_negative_u8);
        delete op;
        lp_info->signed_unit_operator = nullptr;
    }

    // Free constraint and variable bound vectors
    release_allocation(lp_info->AL);
    release_allocation(lp_info->AU);
    release_allocation(lp_info->l);
    release_allocation(lp_info->u);
    release_allocation(lp_info->c);
    release_allocation(lp_info->coefficient_dictionary);
    release_allocation(lp_info->AT_value_codes);
    release_allocation(lp_info->AT_dictionary_packed_u32);
    release_allocation(lp_info->AT_dictionary_indices_u16);
    release_allocation(lp_info->AT_dictionary_indices_u32);
    release_allocation(lp_info->AT_dictionary_codes_u8);
    release_allocation(lp_info->AT_dictionary_codes_u16);
    release_allocation(lp_info->A_coefficient_dictionary);
    release_allocation(lp_info->A_dictionary_packed_u32);
    release_allocation(lp_info->A_dictionary_indices_u32);
    release_allocation(lp_info->A_dictionary_codes_u16);
    lp_info->has_original_coefficient_dictionary = false;
    lp_info->coefficient_dictionary_size = 0;
    lp_info->packed_dictionary_storage =
        HPRLPPackedDictionaryStorage::None;
    lp_info->packed_dictionary_index_bits = 0;
    lp_info->packed_dictionary_code_bits = 0;
    lp_info->A_coefficient_dictionary_size = 0;
    lp_info->A_packed_dictionary_storage =
        HPRLPPackedDictionaryStorage::None;
    lp_info->A_packed_dictionary_code_bits = 0;
    lp_info->packed_state_plan = HPRLPPackedStatePlan{};
}

void free_iteration_workspace(HPRLP_workspace_gpu *workspace) {
    free_workspace_impl(workspace, false, true);
}

void free_workspace(HPRLP_workspace_gpu *workspace) {
    free_workspace_impl(workspace, false);
}
void free_workspace_on_error(HPRLP_workspace_gpu *workspace) noexcept {
    try { free_workspace_impl(workspace, true); }
    catch (...) { std::fputs("[warning] workspace cleanup failed\n", stderr); }
}
void free_lp_info(LP_info_gpu *lp_info) {
    free_lp_info_impl(lp_info, false);
}
void free_lp_info_on_error(LP_info_gpu *lp_info) noexcept {
    try { free_lp_info_impl(lp_info, true); }
    catch (...) { std::fputs("[warning] model cleanup failed\n", stderr); }
}

void free_lp_info_cpu(LP_info_cpu *lp_info) {
    /*
     * Free CPU memory allocated in build_model_from_arrays() or build_model_from_mps().
     * This is used to clean up LP_info_cpu structures after solving.
     * Note: AT is no longer stored in LP_info_cpu; it's generated on-the-fly
     */
    if (!lp_info) return;

    // Free sparse matrix A
    if (lp_info->A) {
        if (lp_info->A->rowPtr) free(lp_info->A->rowPtr);
        if (lp_info->A->rowPtr64) free(lp_info->A->rowPtr64);
        if (lp_info->A->colIndex) free(lp_info->A->colIndex);
        if (lp_info->A->colIndex64) free(lp_info->A->colIndex64);
        if (lp_info->A->value) free(lp_info->A->value);
        free(lp_info->A);
        lp_info->A = nullptr;
    }

    // Free constraint and variable bound vectors
    if (lp_info->AL) {
        free(lp_info->AL);
        lp_info->AL = nullptr;
    }
    if (lp_info->AU) {
        free(lp_info->AU);
        lp_info->AU = nullptr;
    }
    if (lp_info->l) {
        free(lp_info->l);
        lp_info->l = nullptr;
    }
    if (lp_info->u) {
        free(lp_info->u);
        lp_info->u = nullptr;
    }
    if (lp_info->c) {
        free(lp_info->c);
        lp_info->c = nullptr;
    }
}
