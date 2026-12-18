// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Refresh the fixed-column contribution without changing borrowed delta lifetimes.

void compute_fixed_shift(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool include_delta_baseline = false) {
    auto &cache = state->fixed_shift_cache;
    cache.ensure(workspace->n, workspace->m);
    state->row_fixed_shift = cache.shift;
    if (workspace->n > 0) {
        fixed_values_from_mask_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->n), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            cache.values, state->x_bar_mask, workspace->l, workspace->u,
            workspace->n);
        CUDA_CHECK(cudaGetLastError());
    }
    if (include_delta_baseline && state->delta_count > 0) {
        // A retained delta operator applies A_delta*(x_hat-old_fixed). Add
        // its old fixed contribution here, even though these columns are
        // free in the current mathematical mask, so the two terms cancel.
        restore_delta_fixed_values_kernel<<<
            HPRLP_NUM_BLOCKS(state->delta_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            cache.values, state->delta_free_to_original,
            state->delta_old_mask, workspace->l, workspace->u,
            state->delta_count);
        CUDA_CHECK(cudaGetLastError());
        // These inputs are borrowed from delta storage, unlike the persistent
        // cache output. The following mode check may immediately rebase and
        // cudaFree them; cudaFree does not synchronize cudaMallocAsync storage.
        // Finish this read before returning control to that destruction path.
        // The full-A SpMV below uses only solve-lifetime storage and can stay
        // asynchronous. Ordinary builds and empty-delta refreshes need no wait.
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    }

    // SpMVOp only supports NON_TRANSPOSE, so compute the algebraically
    // equivalent A*x_fixed using the existing explicit CSR plan for A. Values
    // are recomputed on every build, including changed anchors/bound sides;
    // only allocation and descriptor ownership are cached.
    CUSPARSE_spmvop_A *spmv = workspace->spmv_A;
    HPRLP_FLOAT alpha = 1.0;
    HPRLP_FLOAT beta = 0.0;
    check_cusparse(hprlp_run_spmvop(
        spmv->cusparseHandle, spmv->operation, &alpha, &beta,
        cache.values_descr, cache.shift_descr, cache.shift_descr),
        "compute fixed shift with A SpMVOp");
    // All consumers use workspace->stream and the build synchronizes before
    // publishing built=true. Persistent descriptors/storage need no extra
    // synchronization here to release a temporary vector.
}
