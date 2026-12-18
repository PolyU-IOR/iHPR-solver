// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Construct selected CSR with safe index widths and finish its column workspace.

// Build selected columns from a wide source without truncating a source or
// destination entry position. The sieved matrix chooses its own offset width.
void build_selected_csr_from_wide_source(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const sparseMatrix *source,
    const int *selected_to_original,
    int selected_count,
    sparseMatrix *selected,
    sparseMatrix *transposed) {
    if (!source || !source->rowPtr64) {
        throw std::runtime_error("wide sieved source has no int64 offsets");
    }
    selected->row = selected_count;
    selected->col = source->col;
    std::int64_t *wide_offsets = nullptr;
    allocate_device(
        &wide_offsets, static_cast<std::size_t>(selected_count) + 1);
    CUDA_CHECK(cudaMemsetAsync(
        wide_offsets, 0, sizeof(std::int64_t), workspace->stream));
    if (selected_count > 0) {
        selected_csr_row_lengths_kernel<<<
            HPRLP_NUM_BLOCKS(selected_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            wide_offsets, selected_to_original, source->rowPtr64,
            selected_count);
        std::size_t scan_bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            nullptr, scan_bytes, wide_offsets + 1, wide_offsets + 1,
            selected_count, workspace->stream));
        ensure_device_byte_capacity(
            &state->construction_temp,
            &state->construction_temp_capacity, scan_bytes);
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(
            state->construction_temp, scan_bytes,
            wide_offsets + 1, wide_offsets + 1,
            selected_count, workspace->stream));
    }
    std::int64_t sieved_nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(
        &sieved_nnz, wide_offsets + selected_count,
        sizeof(sieved_nnz), cudaMemcpyDeviceToHost, workspace->stream));
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    if (sieved_nnz < 0 || sieved_nnz > source->numElements) {
        cudaFree(wide_offsets);
        throw std::runtime_error("invalid wide sieved nnz");
    }
    selected->numElements = sieved_nnz;
    const bool wide_sieved =
        sieved_nnz > std::numeric_limits<int>::max();
    const bool wide_column_ids = wide_sieved &&
        (source->colIndex64 != nullptr || !HPRLP_HAS_CUSPARSE_SPMVOP);
    if (wide_sieved) {
        selected->rowPtr64 = wide_offsets;
    } else {
        allocate_device(
            &selected->rowPtr,
            static_cast<std::size_t>(selected_count) + 1);
        narrow_sieved_offsets_kernel<<<
            HPRLP_NUM_BLOCKS(selected_count + 1), HPRLP_NUM_THREADS,
            0, workspace->stream>>>(
            selected->rowPtr, wide_offsets, selected_count + 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(wide_offsets));
    }
    allocate_device(&selected->value,
                    static_cast<std::size_t>(sieved_nnz));
    if (wide_column_ids) {
        allocate_device(&selected->colIndex64,
                        static_cast<std::size_t>(sieved_nnz));
    } else {
        allocate_device(&selected->colIndex,
                        static_cast<std::size_t>(sieved_nnz));
    }
    if (selected_count > 0 && sieved_nnz > 0) {
        const dim3 grid(static_cast<unsigned>(selected_count));
        if (wide_column_ids) {
            if (source->colIndex64) {
                copy_selected_csr_rows_kernel<<<
                    grid, 256, 0, workspace->stream>>>(
                    selected->colIndex64, selected->value,
                    selected->rowPtr64, selected_to_original,
                    source->rowPtr64, source->colIndex64, source->value,
                    selected_count);
            } else {
                copy_selected_csr_rows_kernel<<<
                    grid, 256, 0, workspace->stream>>>(
                    selected->colIndex64, selected->value,
                    selected->rowPtr64, selected_to_original,
                    source->rowPtr64, source->colIndex, source->value,
                    selected_count);
            }
        } else if (wide_sieved) {
            copy_selected_csr_rows_kernel<<<
                grid, 256, 0, workspace->stream>>>(
                selected->colIndex, selected->value,
                selected->rowPtr64, selected_to_original,
                source->rowPtr64, source->colIndex, source->value,
                selected_count);
        } else if (source->colIndex64) {
            copy_selected_csr_rows_kernel<<<
                grid, 256, 0, workspace->stream>>>(
                selected->colIndex, selected->value,
                selected->rowPtr, selected_to_original,
                source->rowPtr64, source->colIndex64, source->value,
                selected_count);
        } else {
            copy_selected_csr_rows_kernel<<<
                grid, 256, 0, workspace->stream>>>(
                selected->colIndex, selected->value,
                selected->rowPtr, selected_to_original,
                source->rowPtr64, source->colIndex, source->value,
                selected_count);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (wide_sieved) {
        sparseMatrix *transpose = nullptr;
        if (!build_stable_device_transpose(selected, &transpose) ||
            transpose == nullptr) {
            throw std::runtime_error("wide sieved transpose failed");
        }
        *transposed = *transpose;
        delete transpose;
    } else {
        transpose_csr(
            *selected, transposed, workspace->stream,
            state->transpose_handle, &state->construction_temp,
            &state->construction_temp_capacity);
    }
}
#include "../pre_epoch/wide_row.inc.cu"

bool finish_selected_csr_from_wide_source(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    const HPRLP_parameters *parameters, int iteration,
    std::chrono::steady_clock::time_point started) {
    // The retained CSR exceeds int32. Its fused kernels read int64 CSR
    // positions directly and need no packed entry-position metadata.
    state->use_fused_x = parameters != nullptr &&
        !parameters->CUSPARSE_spmv;
    state->use_fused_y = state->use_fused_x;
    workspace->sieved_backend_autotune_done = true;
    workspace->sieved_use_fused_x = false;
    workspace->sieved_use_fused_y = false;
    state->profile_done = true;

    allocate_device(&state->x, state->free_count);
    allocate_device(&state->x_bar, state->free_count);
    allocate_device(&state->x_hat, state->free_count);
    allocate_device(&state->last_x, state->free_count);
    allocate_device(&state->lower, state->free_count);
    allocate_device(&state->upper, state->free_count);
    allocate_device(&state->objective, state->free_count);
    allocate_device(&state->bound_type, state->free_count);
    allocate_device(&state->ATy, state->free_count);
    allocate_device(&state->Ax, workspace->m);
    if (state->free_count > 0) {
        gather_sieved_state_kernel<<<
            HPRLP_NUM_BLOCKS(state->free_count), HPRLP_NUM_THREADS,
            0, workspace->stream>>>(
            state->x, state->x_bar, state->x_hat, state->last_x,
            state->lower, state->upper, state->objective,
            state->bound_type, workspace->x, workspace->x_bar,
            workspace->x_hat, workspace->last_x, workspace->l,
            workspace->u, workspace->c, workspace->x_bound_type,
            state->free_to_original, state->free_count);
    }
    compute_fixed_shift(workspace, state);
    scatter_fixed_bounds_kernel<<<
        HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS,
        0, workspace->stream>>>(
        workspace->x, workspace->x_bar, workspace->x_hat,
        workspace->last_x, workspace->l, workspace->u,
        state->x_bar_mask, workspace->n);
    prepare_sieved_spmv(workspace, state);
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    state->rebuilds += 1;
    state->built = true;
    state->last_rebuild_iteration = iteration;
    state->last_free_columns = state->free_count;
    state->build_time += std::chrono::duration<HPRLP_FLOAT>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << "  sieved adaptive CSR: source_nnz="
              << workspace->A->numElements
              << " sieved_nnz=" << state->AT.numElements
              << " offset_bits="
              << (state->AT.rowPtr64 ? 64 : 32)
              << " backend="
              << (state->use_fused_x ? "wide-fused" : "cusparse")
              << std::endl;
    return true;
}
