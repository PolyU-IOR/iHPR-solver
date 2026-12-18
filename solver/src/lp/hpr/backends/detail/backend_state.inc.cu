namespace {

void refresh_paired_scaled_cache(HPRLP_workspace_gpu *ws) {
    const bool signed_pair =
        is_signed_x_backend(ws->x_backend) &&
        is_signed_y_backend(ws->y_backend) &&
        ws->signed_unit_operator_ready;
    const bool factorized_stencil_pair =
        ws->x_backend == HPRLPXBackend::FactorizedStencil &&
        ws->y_backend == HPRLPYBackend::FactorizedStencil &&
        ws->windowed_stencil_operator_ready;
    const bool packed_dictionary_pair =
        is_dictionary_x_backend(ws->x_backend) &&
        is_dictionary_y_backend(ws->y_backend) &&
        ws->dictionary_operator_x_ready &&
        ws->dictionary_operator_y_ready;
    const bool row_template_pair =
        ws->x_backend == HPRLPXBackend::RowTemplate &&
        ws->y_backend == HPRLPYBackend::RowTemplate &&
        ws->row_template_operator_ready;
    const bool affine_block_pair =
        ws->x_backend == HPRLPXBackend::AffineBlock &&
        ws->y_backend == HPRLPYBackend::AffineBlock &&
        ws->affine_block_operator_ready;
    const bool unit_coltile_pair =
        ws->x_backend == HPRLPXBackend::UnitFactorized &&
        ws->y_backend == HPRLPYBackend::UnitColTile &&
        ws->unit_operator_x_ready && ws->unit_coltile_ready;
    if ((!signed_pair && !factorized_stencil_pair &&
         !packed_dictionary_pair && !row_template_pair &&
         !affine_block_pair && !unit_coltile_pair) ||
        ws->inverse_row_norm == nullptr ||
        ws->inverse_col_norm == nullptr ||
        ws->unit_scaled_y == nullptr ||
        ws->unit_scaled_x_hat == nullptr) {
        return;
    }
    vector_dot_product_kernel<<<HPRLP_NUM_BLOCKS(ws->m), HPRLP_NUM_THREADS, 0,
                                ws->stream>>>(
        ws->y, ws->inverse_row_norm, ws->unit_scaled_y, ws->m, false);
    vector_dot_product_kernel<<<HPRLP_NUM_BLOCKS(ws->n), HPRLP_NUM_THREADS, 0,
                                ws->stream>>>(
        ws->x_hat, ws->inverse_col_norm, ws->unit_scaled_x_hat, ws->n,
        false);
    if (ws->unit_scaled_x_hat_nonzero != nullptr) {
        mark_raw_positive_zero_flags_kernel<<<
            HPRLP_NUM_BLOCKS(ws->n), HPRLP_NUM_THREADS, 0, ws->stream>>>(
            ws->unit_scaled_x_hat, ws->unit_scaled_x_hat_nonzero, ws->n);
    }
}

class SavedBackendState : public hprlp::AutotuneStateSnapshot {
public:
    explicit SavedBackendState(HPRLP_workspace_gpu *ws)
        : hprlp::AutotuneStateSnapshot({
              {ws->x, static_cast<std::size_t>(ws->n) * sizeof(HPRLP_FLOAT)},
              {ws->x_hat, static_cast<std::size_t>(ws->n) * sizeof(HPRLP_FLOAT)},
              {ws->x_bar, static_cast<std::size_t>(ws->n) * sizeof(HPRLP_FLOAT)},
              {ws->y, static_cast<std::size_t>(ws->m) * sizeof(HPRLP_FLOAT)},
              {ws->y_hat, static_cast<std::size_t>(ws->m) * sizeof(HPRLP_FLOAT)},
              {ws->y_bar, static_cast<std::size_t>(ws->m) * sizeof(HPRLP_FLOAT)},
              {ws->y_obj, static_cast<std::size_t>(ws->m) * sizeof(HPRLP_FLOAT)},
              {ws->z_bar, static_cast<std::size_t>(ws->n) * sizeof(HPRLP_FLOAT)},
              {ws->Ax, static_cast<std::size_t>(ws->m) * sizeof(HPRLP_FLOAT)},
              {ws->ATy, static_cast<std::size_t>(ws->n) * sizeof(HPRLP_FLOAT)}},
              ws->stream) {
        if (host_backed()) {
            std::cout << "Autotune state snapshot: host fallback ("
                      << bytes() << " bytes; device allocation OOM)\n"
                      << std::flush;
        }
    }
};

} // namespace
