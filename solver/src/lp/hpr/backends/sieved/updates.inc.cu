// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Sieved X/Y dispatch, deferred empty-row updates and complete-pair bodies.

void enqueue_sieved_x_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool use_delta) {
    // Keep every signed base X/Y variant intact after fixed columns are
    // released.  The signed Y kernel assigned to each base row also traverses
    // that row's sparse delta entries, avoiding both a generic base SpMV and a
    // separate full-row correction pass.
    const bool use_specialized_delta_pair =
        use_delta &&
        state->use_signed_factorized;
    // Dictionary X/Y can likewise retain their packed base representation;
    // each Y row folds its sparse delta correction into the existing launch.
    const bool use_dictionary_delta_pair =
        use_delta &&
        state->use_packed_dictionary_x && state->use_packed_dictionary;
    const bool use_unit_delta_pair =
        use_delta && state->use_unit_factorized;
    // An epoch may start with B empty and subsequently release columns into
    // delta. No base SpMV descriptor or base launch exists in that case.
    if (state->base_count > 0) {
        if (state->use_packed_dictionary_x &&
            (!use_delta || use_dictionary_delta_pair ||
             !state->use_packed_dictionary ||
             state->use_fixed_degree_dictionary_x)) {
            if (state->use_fixed_degree_dictionary_x) {
                packed_dictionary_update_x_fixed_degree_run_kernel<<<
                    (state->base_count + kSievedSignedXThreads - 1) /
                        kSievedSignedXThreads,
                    kSievedSignedXThreads, 0, workspace->stream>>>(
                    state->x, state->x_hat, state->lower, state->upper,
                    state->bound_type, state->objective, state->last_x,
                    workspace->unit_scaled_y,
                    state->sieved_inverse_col_norm,
                    state->use_packed_dictionary
                        ? state->sieved_scaled_x_hat : nullptr,
                    HPRLPPackedStatePlan{},
                    workspace->coefficient_dictionary,
                    state->dictionary_AT_entries_soa,
                    workspace->packed_dictionary_code_bits,
                    workspace->Halpern_params,
                    workspace->halpern_factors, 0, state->base_count,
                    state->fixed_degree_dictionary_x_degree);
            } else {
                const HPRLP_packed_dictionary_x_view_gpu view{
                    state->x, state->x_hat, state->lower, state->upper,
                    state->bound_type, state->objective, state->last_x,
                    workspace->unit_scaled_y,
                    state->sieved_inverse_col_norm,
                    state->use_packed_dictionary
                        ? state->sieved_scaled_x_hat : nullptr,
                    HPRLPPackedStatePlan{},
                    workspace->coefficient_dictionary,
                    state->dictionary_AT_entries_u32, state->AT.rowPtr,
                    workspace->packed_dictionary_code_bits,
                    state->AT_rows_short, state->AT_short_count,
                    state->signed_AT_rows_medium,
                    state->signed_AT_medium_count,
                    state->signed_AT_rows_long,
                    state->signed_AT_long_count, true};
                hprlp_enqueue_packed_dictionary_x(
                    view, workspace->Halpern_params,
                    workspace->halpern_factors, kSievedSignedYThreads,
                    workspace->stream);
            }
        } else if (state->use_signed_factorized &&
                   (!use_delta || use_specialized_delta_pair)) {
            if (state->signed_x_uses_split_u16) {
                const HPRLP_signed_unit_x_split_u16_view_gpu view{
                    state->base_count, state->x, state->x_hat,
                    state->lower, state->upper, state->bound_type,
                    state->objective, state->last_x,
                    workspace->unit_scaled_y,
                    state->sieved_scaled_x_hat, nullptr,
                    state->sieved_inverse_col_norm, state->AT.rowPtr,
                    state->signed_AT_constraint_index,
                    state->signed_AT_negative};
                hprlp_enqueue_signed_unit_x_split_u16_scalar(
                    view, workspace->Halpern_params,
                    workspace->halpern_factors, kSievedSignedXThreads,
                    workspace->stream);
            } else if (state->signed_x_uses_scalar) {
                const HPRLP_signed_unit_x_packed_view_gpu view{
                    state->base_count, state->x, state->x_hat,
                    state->lower, state->upper, state->bound_type,
                    state->objective, state->last_x,
                    workspace->unit_scaled_y,
                    state->sieved_scaled_x_hat, nullptr,
                    state->sieved_inverse_col_norm, state->AT.rowPtr,
                    state->signed_AT_entries_u16,
                    state->signed_AT_entries_u32};
                hprlp_enqueue_signed_unit_x_packed_scalar(
                    view, workspace->Halpern_params,
                    workspace->halpern_factors, kSievedSignedXThreads,
                    workspace->stream);
            } else {
                const HPRLP_signed_unit_x_packed_bucket_view_gpu view{
                    {state->base_count, state->x, state->x_hat,
                     state->lower, state->upper, state->bound_type,
                     state->objective, state->last_x,
                     workspace->unit_scaled_y,
                     state->sieved_scaled_x_hat, nullptr,
                     state->sieved_inverse_col_norm, state->AT.rowPtr,
                     state->signed_AT_entries_u16,
                     state->signed_AT_entries_u32},
                    state->AT_rows_short, state->AT_short_count,
                    state->signed_AT_rows_medium,
                    state->signed_AT_medium_count,
                    state->signed_AT_rows_long,
                    state->signed_AT_long_count};
                hprlp_enqueue_signed_unit_x_packed_bucketed(
                    view, workspace->Halpern_params,
                    workspace->halpern_factors,
                    kSievedSignedXThreads, kSievedSignedYThreads,
                    workspace->stream);
            }
        } else if (state->use_unit_factorized &&
                   (!use_delta || use_unit_delta_pair)) {
            const HPRLP_unit_factorized_x_view_gpu view{
                workspace->m, state->base_count,
                state->x, state->x_hat, state->lower, state->upper,
                state->bound_type,
                state->objective, state->last_x, workspace->unit_scaled_y,
                state->sieved_inverse_col_norm,
                state->use_unit_active_scatter
                    ? nullptr : state->sieved_scaled_x_hat,
                state->use_unit_active_scatter ? state->Ax : nullptr,
                state->AT.rowPtr, state->unit_AT_constraint_index};
            hprlp_enqueue_unit_factorized_x_scalar(
                view, workspace->Halpern_params,
                workspace->halpern_factors, workspace->uniform_unit_sign,
                kSievedVectorThreads, workspace->stream);
        } else if (state->use_fused_x) {
            if (state->AT.rowPtr64 != nullptr) {
                if (state->AT.colIndex64 != nullptr) {
                    hprlp_wide_fused_x_kernel<<<
                        state->base_count, 256, 0, workspace->stream>>>(
                        state->x, state->x_hat, state->lower, state->upper,
                        state->bound_type, state->objective, state->last_x,
                        workspace->y, state->AT.rowPtr64,
                        state->AT.colIndex64, state->AT.value,
                        workspace->Halpern_params, workspace->halpern_factors,
                        nullptr, nullptr, 0, 0, state->base_count);
                } else {
                    hprlp_wide_fused_x_kernel<<<
                        state->base_count, 256, 0, workspace->stream>>>(
                        state->x, state->x_hat, state->lower, state->upper,
                        state->bound_type, state->objective, state->last_x,
                        workspace->y, state->AT.rowPtr64,
                        state->AT.colIndex, state->AT.value,
                        workspace->Halpern_params, workspace->halpern_factors,
                        nullptr, nullptr, 0, 0, state->base_count);
                }
            } else {
            if (state->AT_short_count > 0) fused_sieved_x_short_kernel<<<
                HPRLP_NUM_BLOCKS(state->AT_short_count), HPRLP_NUM_THREADS, 0,
                workspace->stream>>>(
                state->x, state->x_hat, state->lower, state->upper,
                state->bound_type, state->objective, state->last_x,
                workspace->y,
                state->AT.rowPtr, state->AT.colIndex, state->AT.value,
                workspace->Halpern_params, workspace->halpern_factors,
                state->AT_rows_short, state->AT_short_count);
            if (state->AT_warp_count > 0) fused_sieved_x_warp_kernel<<<
                (state->AT_warp_count + 15) / 16, 512, 0,
                workspace->stream>>>(
                state->x, state->x_hat, state->lower, state->upper,
                state->bound_type, state->objective, state->last_x,
                workspace->y,
                state->AT.rowPtr, state->AT.colIndex, state->AT.value,
                workspace->Halpern_params, workspace->halpern_factors,
                state->AT_rows_warp, state->AT_warp_count);
            }
        } else {
            CUSPARSE_spmvop_AT &at = state->spmv_AT;
            check_cusparse(hprlp_run_spmvop(
                at.cusparseHandle, at.operation, &at.alpha, &at.beta,
                at.y_cusparseDescr, at.ATy_cusparseDescr,
                at.ATy_cusparseDescr), "capture sieved AT SpMVOp");
            update_sieved_x_from_aty_kernel<<<
                (state->base_count + kSievedVectorThreads - 1) /
                    kSievedVectorThreads,
                kSievedVectorThreads, 0,
                workspace->stream>>>(
                state->x, state->x_hat, state->lower, state->upper,
                state->bound_type, state->ATy, state->objective,
                state->last_x, workspace->Halpern_params,
                workspace->halpern_factors, state->base_count);
        }
    }
    if (use_delta) {
        if (use_specialized_delta_pair) {
            const HPRLP_signed_unit_x_packed_bucket_view_gpu delta_view{
                {state->delta_count, state->delta_x, state->delta_x_hat,
                 state->delta_lower, state->delta_upper,
                 state->delta_bound_type, state->delta_objective,
                 state->delta_last_x, workspace->unit_scaled_y,
                 state->delta_scaled_x_hat, nullptr,
                 state->delta_inverse_col_norm, state->delta_AT.rowPtr,
                 nullptr, state->delta_signed_AT_entries_u32},
                state->delta_AT_rows_short,
                state->delta_AT_short_count,
                state->delta_AT_rows_warp,
                state->delta_AT_warp_count,
                nullptr, 0};
            hprlp_enqueue_signed_unit_x_packed_bucketed(
                delta_view, workspace->Halpern_params,
                workspace->halpern_factors,
                kSievedSignedXThreads, kSievedSignedYThreads,
                workspace->stream);
        } else {
            // Julia updates released delta columns independently of whether
            // the base sieved AT path is fused or cuSPARSE.
            if (state->delta_AT_short_count > 0) {
                if (state->delta_input != nullptr) {
                    fused_sieved_delta_x_short_with_input_kernel<<<
                        HPRLP_NUM_BLOCKS(state->delta_AT_short_count), HPRLP_NUM_THREADS,
                        0, workspace->stream>>>(
                        state->delta_x, state->delta_x_hat,
                        state->delta_input, state->delta_fixed,
                        state->delta_lower, state->delta_upper,
                        state->delta_bound_type, state->delta_objective,
                        state->delta_last_x, workspace->y,
                        state->delta_AT.rowPtr,
                        state->delta_AT.colIndex, state->delta_AT.value,
                        workspace->Halpern_params,
                        workspace->halpern_factors,
                        state->delta_AT_rows_short,
                        state->delta_AT_short_count);
                } else {
                    fused_sieved_x_short_kernel<<<
                    HPRLP_NUM_BLOCKS(state->delta_AT_short_count), HPRLP_NUM_THREADS, 0,
                    workspace->stream>>>(
                    state->delta_x, state->delta_x_hat,
                    state->delta_lower, state->delta_upper,
                    state->delta_bound_type, state->delta_objective,
                    state->delta_last_x, workspace->y,
                    state->delta_AT.rowPtr, state->delta_AT.colIndex,
                    state->delta_AT.value, workspace->Halpern_params,
                    workspace->halpern_factors,
                    state->delta_AT_rows_short,
                    state->delta_AT_short_count);
                }
            }
            if (state->delta_AT_warp_count > 0) {
                if (state->delta_input != nullptr) {
                    fused_sieved_delta_x_warp_with_input_kernel<<<
                        (state->delta_AT_warp_count + 15) / 16, 512, 0,
                        workspace->stream>>>(
                        state->delta_x, state->delta_x_hat,
                        state->delta_input, state->delta_fixed,
                        state->delta_lower, state->delta_upper,
                        state->delta_bound_type, state->delta_objective,
                        state->delta_last_x, workspace->y,
                        state->delta_AT.rowPtr,
                        state->delta_AT.colIndex, state->delta_AT.value,
                        workspace->Halpern_params,
                        workspace->halpern_factors,
                        state->delta_AT_rows_warp,
                        state->delta_AT_warp_count);
                } else {
                    fused_sieved_x_warp_kernel<<<
                    (state->delta_AT_warp_count + 15) / 16, 512, 0,
                    workspace->stream>>>(
                    state->delta_x, state->delta_x_hat,
                    state->delta_lower, state->delta_upper,
                    state->delta_bound_type, state->delta_objective,
                    state->delta_last_x, workspace->y,
                    state->delta_AT.rowPtr, state->delta_AT.colIndex,
                    state->delta_AT.value, workspace->Halpern_params,
                    workspace->halpern_factors,
                    state->delta_AT_rows_warp,
                    state->delta_AT_warp_count);
                }
            }
        }
    }
}

void enqueue_sieved_y_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool use_delta) {
    const bool use_specialized_delta_pair =
        use_delta && state->use_signed_factorized;
    const bool use_dictionary_delta_pair =
        use_delta &&
        state->use_packed_dictionary_x && state->use_packed_dictionary;
    const bool use_unit_delta_pair =
        use_delta && state->use_unit_factorized;
    if (state->use_packed_dictionary &&
        (!use_delta || use_dictionary_delta_pair)) {
        const HPRLP_packed_dictionary_y_view_gpu view{
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            state->sieved_scaled_x_hat, workspace->inverse_row_norm,
            workspace->unit_scaled_y, state->row_fixed_shift,
            workspace->packed_state_plan,
            workspace->A_coefficient_dictionary,
            state->dictionary_A_entries_u32, state->A.rowPtr,
            workspace->A_packed_dictionary_code_bits,
            state->A_rows_short, state->A_short_count,
            state->signed_A_rows_medium, state->signed_A_medium_count,
            state->signed_A_rows_long, state->signed_A_long_count,
            use_dictionary_delta_pair ? state->delta_x_hat : nullptr,
            use_dictionary_delta_pair ? state->delta_lower : nullptr,
            use_dictionary_delta_pair ? state->delta_upper : nullptr,
            use_dictionary_delta_pair ? state->delta_old_mask : nullptr,
            use_dictionary_delta_pair ? state->delta_A.rowPtr : nullptr,
            use_dictionary_delta_pair ? state->delta_A.colIndex : nullptr,
            use_dictionary_delta_pair ? state->delta_A.value : nullptr,
            true};
        hprlp_enqueue_packed_dictionary_y(
            view, workspace->Halpern_params,
            workspace->halpern_factors, kSievedSignedYThreads,
            workspace->stream);
    } else if (state->use_signed_factorized &&
               (!use_delta || use_specialized_delta_pair)) {
        if (state->signed_y_uses_combined) {
            const HPRLP_signed_unit_y_combined_view_gpu view{
                workspace->m, workspace->y, workspace->AL, workspace->AU,
                workspace->y_bound_type, workspace->last_y,
                state->sieved_scaled_x_hat, nullptr,
                workspace->unit_scaled_y, state->row_fixed_shift,
                workspace->inverse_row_norm, state->A.rowPtr,
                state->signed_A_entries_u16,
                state->signed_A_entries_u32,
                state->signed_A_rows_medium,
                state->signed_A_medium_count,
                state->signed_A_rows_long,
                state->signed_A_long_count,
                use_specialized_delta_pair
                    ? state->delta_scaled_x_hat : nullptr,
                use_specialized_delta_pair
                    ? state->delta_scaled_fixed : nullptr,
                use_specialized_delta_pair ? state->delta_A.rowPtr : nullptr,
                use_specialized_delta_pair
                    ? state->delta_signed_A_entries_u32 : nullptr,
                use_specialized_delta_pair
                    ? state->delta_signed_A_nonempty_words : nullptr};
            hprlp_enqueue_signed_unit_y_combined(
                view, workspace->Halpern_params,
                workspace->halpern_factors, kSievedSignedYThreads,
                workspace->stream);
        } else if (state->signed_y_uses_scalar) {
            const HPRLP_signed_unit_y_scalar_view_gpu base_view{
                workspace->m, workspace->y, workspace->AL, workspace->AU,
                workspace->y_bound_type, workspace->last_y,
                state->sieved_scaled_x_hat, nullptr,
                workspace->unit_scaled_y, state->row_fixed_shift,
                workspace->inverse_row_norm, state->A.rowPtr,
                state->signed_A_entries_u16,
                state->signed_A_entries_u32};
            if (use_specialized_delta_pair) {
                const HPRLP_signed_unit_y_scalar_delta_view_gpu view{
                    base_view, state->delta_scaled_x_hat,
                    state->delta_scaled_fixed, state->delta_A.rowPtr,
                    state->delta_signed_A_entries_u32};
                hprlp_enqueue_signed_unit_y_scalar_delta(
                    view, workspace->Halpern_params,
                    workspace->halpern_factors, kSievedSignedXThreads,
                    workspace->stream);
            } else {
                hprlp_enqueue_signed_unit_y_scalar(
                    base_view, workspace->Halpern_params,
                    workspace->halpern_factors, kSievedSignedXThreads,
                    workspace->stream);
            }
        } else {
            const HPRLP_signed_unit_y_bucket_view_gpu view{
                {workspace->m, workspace->y, workspace->AL,
                 workspace->AU, workspace->y_bound_type,
                 workspace->last_y, state->sieved_scaled_x_hat, nullptr,
                 workspace->unit_scaled_y, state->row_fixed_shift,
                 workspace->inverse_row_norm, state->A.rowPtr,
                 state->signed_A_entries_u16,
                 state->signed_A_entries_u32},
                state->A_rows_short, state->A_short_count,
                state->signed_A_rows_medium,
                state->signed_A_medium_count,
                state->signed_A_rows_long,
                state->signed_A_long_count,
                use_specialized_delta_pair
                    ? state->delta_scaled_x_hat : nullptr,
                use_specialized_delta_pair
                    ? state->delta_scaled_fixed : nullptr,
                use_specialized_delta_pair ? state->delta_A.rowPtr : nullptr,
                use_specialized_delta_pair
                    ? state->delta_signed_A_entries_u32 : nullptr};
            hprlp_enqueue_signed_unit_y_bucketed(
                view, workspace->Halpern_params,
                workspace->halpern_factors, kSievedSignedXThreads,
                kSievedSignedYThreads, workspace->stream);
        }
    } else if (state->use_unit_active_scatter &&
               (!use_delta || use_unit_delta_pair)) {
        sieved_unit_active_scatter_y_kernel<<<
            (workspace->m + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, state->Ax,
            workspace->inverse_row_norm, workspace->unit_scaled_y,
            state->row_fixed_shift, state->delta_x_hat,
            state->delta_lower, state->delta_upper, state->delta_old_mask,
            state->delta_A.rowPtr, state->delta_A.colIndex,
            state->delta_A.value, use_unit_delta_pair,
            workspace->Halpern_params,
            workspace->halpern_factors, workspace->uniform_unit_sign,
            workspace->m);
    } else if (state->use_unit_factorized &&
               (!use_delta || use_unit_delta_pair)) {
        sieved_unit_factorized_y_kernel<<<
            workspace->m, kSievedUnitYThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            state->sieved_scaled_x_hat, workspace->inverse_row_norm,
            workspace->unit_scaled_y, state->row_fixed_shift,
            state->A.rowPtr, state->A.colIndex, state->delta_x_hat,
            state->delta_lower, state->delta_upper, state->delta_old_mask,
            state->delta_A.rowPtr, state->delta_A.colIndex,
            state->delta_A.value, use_unit_delta_pair,
            workspace->Halpern_params,
            workspace->halpern_factors, workspace->uniform_unit_sign,
            workspace->m);
    } else if (state->use_fused_y) {
        if (state->A.rowPtr64 != nullptr) {
            if (state->A.colIndex64 != nullptr) {
                hprlp_wide_fused_y_kernel<<<
                    workspace->m, 256, 0, workspace->stream>>>(
                    workspace->y, workspace->AL, workspace->AU,
                    workspace->y_bound_type, workspace->last_y,
                    state->x_hat, state->A.rowPtr64,
                    state->A.colIndex64, state->A.value,
                    workspace->Halpern_params, workspace->halpern_factors,
                    nullptr, nullptr, state->row_fixed_shift,
                    0, 0, workspace->m);
            } else {
                hprlp_wide_fused_y_kernel<<<
                    workspace->m, 256, 0, workspace->stream>>>(
                    workspace->y, workspace->AL, workspace->AU,
                    workspace->y_bound_type, workspace->last_y,
                    state->x_hat, state->A.rowPtr64,
                    state->A.colIndex, state->A.value,
                    workspace->Halpern_params, workspace->halpern_factors,
                    nullptr, nullptr, state->row_fixed_shift,
                    0, 0, workspace->m);
            }
        } else {
        if (state->A_short_count > 0) fused_sieved_y_short_kernel<<<
            HPRLP_NUM_BLOCKS(state->A_short_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, state->x_hat, state->A.rowPtr, state->A.colIndex, state->A.value,
            state->row_fixed_shift, state->delta_x_hat,
            state->delta_lower, state->delta_upper, state->delta_old_mask,
            state->delta_A.rowPtr, state->delta_A.colIndex,
            state->delta_A.value, use_delta, workspace->Halpern_params,
            workspace->halpern_factors, state->A_rows_short,
            state->A_short_count);
        if (state->A_warp_count > 0) fused_sieved_y_warp_kernel<<<
            (state->A_warp_count + 15) / 16, 512, 0,
            workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, state->x_hat, state->A.rowPtr, state->A.colIndex, state->A.value,
            state->row_fixed_shift, state->delta_x_hat,
            state->delta_lower, state->delta_upper, state->delta_old_mask,
            state->delta_A.rowPtr, state->delta_A.colIndex,
            state->delta_A.value, use_delta, workspace->Halpern_params,
            workspace->halpern_factors, state->A_rows_warp,
            state->A_warp_count);
        }
    } else {
        if (state->base_count > 0) {
            CUSPARSE_spmvop_A &a = state->spmv_A;
            check_cusparse(hprlp_run_spmvop(
                a.cusparseHandle, a.operation, &a.alpha, &a.beta,
                a.x_hat_cusparseDescr, a.Ax_cusparseDescr,
                a.Ax_cusparseDescr), "capture sieved A SpMVOp");
        } else {
            CUDA_CHECK(cudaMemsetAsync(
                state->Ax, 0,
                static_cast<std::size_t>(workspace->m) * sizeof(HPRLP_FLOAT),
                workspace->stream));
        }
        if (use_delta) {
            update_sieved_y_delta_kernel<<<
                (workspace->m + kSievedVectorThreads - 1) /
                    kSievedVectorThreads,
                kSievedVectorThreads, 0,
                workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU,
                workspace->y_bound_type, workspace->last_y, state->Ax,
                state->row_fixed_shift, state->delta_x_hat,
                state->delta_lower, state->delta_upper,
                state->delta_old_mask, state->delta_A.rowPtr,
                state->delta_A.colIndex, state->delta_A.value,
                state->use_packed_dictionary_x
                    ? workspace->unit_scaled_y : nullptr,
                workspace->inverse_row_norm,
                workspace->Halpern_params, workspace->halpern_factors,
                workspace->m);
        } else {
            add_fixed_shift_kernel<<<
                (workspace->m + kSievedVectorThreads - 1) /
                    kSievedVectorThreads,
                kSievedVectorThreads, 0,
                workspace->stream>>>(
                state->Ax, state->row_fixed_shift, workspace->m);
            update_y_normal_kernel<<<
                (workspace->m + kSievedYThreads - 1) / kSievedYThreads,
                kSievedYThreads, 0,
                workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU, state->Ax,
                workspace->last_y, workspace->Halpern_params,
                workspace->halpern_factors, workspace->m);
        }
    }
    // Packed-dictionary X consumes y pre-scaled by the row norm. Paired
    // dictionary Y maintains that cache without a delta, and the generic
    // delta-Y kernel above can write it while updating y. Other mixed paths
    // need one explicit refresh for the next iteration.
    const bool y_kernel_wrote_scaled_y =
        (state->use_packed_dictionary && !use_delta) ||
        (use_delta && !state->use_fused_y);
    if (state->use_packed_dictionary_x && !y_kernel_wrote_scaled_y) {
        vector_dot_product_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), HPRLP_NUM_THREADS, 0, workspace->stream>>>(
            workspace->y, workspace->inverse_row_norm,
            workspace->unit_scaled_y, workspace->m, false);
    }
}

void enqueue_sieved_signed_nonempty_y_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    const bool use_delta = state->delta_count > 0;
    const HPRLP_signed_unit_y_bucket_view_gpu view{
        {workspace->m, workspace->y, workspace->AL,
         workspace->AU, workspace->y_bound_type,
         workspace->last_y, state->sieved_scaled_x_hat, nullptr,
         workspace->unit_scaled_y, state->row_fixed_shift,
         workspace->inverse_row_norm, state->A.rowPtr,
         state->signed_A_entries_u16,
         state->signed_A_entries_u32},
        state->signed_A_rows_short_nonempty,
        state->signed_A_short_nonempty_count,
        state->signed_A_rows_medium,
        state->signed_A_medium_count,
        state->signed_A_rows_long,
        state->signed_A_long_count,
        use_delta ? state->delta_scaled_x_hat : nullptr,
        use_delta ? state->delta_scaled_fixed : nullptr,
        use_delta ? state->delta_A.rowPtr : nullptr,
        use_delta ? state->delta_signed_A_entries_u32 : nullptr};
    hprlp_enqueue_signed_unit_y_bucketed(
        view, workspace->Halpern_params, workspace->halpern_factors,
        kSievedSignedXThreads, kSievedSignedYThreads, workspace->stream);

    if (use_delta && state->signed_delta_only_count > 0) {
        update_sieved_signed_delta_only_y_kernel<<<
            (state->signed_delta_only_count + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            workspace->unit_scaled_y, workspace->inverse_row_norm,
            state->row_fixed_shift, state->delta_scaled_x_hat,
            state->delta_scaled_fixed, state->delta_A.rowPtr,
            state->delta_signed_A_entries_u32,
            state->signed_delta_only_rows,
            state->signed_delta_only_count, workspace->Halpern_params,
            workspace->halpern_factors);
    }
}

void enqueue_sieved_generic_nonempty_y_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool use_delta) {
    if (state->signed_A_short_nonempty_count > 0)
        fused_sieved_y_short_kernel<<<
            HPRLP_NUM_BLOCKS(state->signed_A_short_nonempty_count), HPRLP_NUM_THREADS, 0,
            workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, state->x_hat,
            state->A.rowPtr, state->A.colIndex, state->A.value,
            state->row_fixed_shift, state->delta_x_hat,
            state->delta_lower, state->delta_upper, state->delta_old_mask,
            state->delta_A.rowPtr, state->delta_A.colIndex,
            state->delta_A.value, use_delta, workspace->Halpern_params,
            workspace->halpern_factors,
            state->signed_A_rows_short_nonempty,
            state->signed_A_short_nonempty_count);
    if (state->A_warp_count > 0)
        fused_sieved_y_warp_kernel<<<
            (state->A_warp_count + 15) / 16, 512, 0,
            workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, state->x_hat,
            state->A.rowPtr, state->A.colIndex, state->A.value,
            state->row_fixed_shift, state->delta_x_hat,
            state->delta_lower, state->delta_upper, state->delta_old_mask,
            state->delta_A.rowPtr, state->delta_A.colIndex,
            state->delta_A.value, use_delta, workspace->Halpern_params,
            workspace->halpern_factors, state->A_rows_warp,
            state->A_warp_count);
    if (use_delta && state->signed_delta_only_count > 0)
        update_sieved_dictionary_delta_only_y_kernel<<<
            (state->signed_delta_only_count + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, nullptr,
            workspace->inverse_row_norm, state->row_fixed_shift,
            state->delta_x_hat, state->delta_lower, state->delta_upper,
            state->delta_old_mask, state->delta_A.rowPtr,
            state->delta_A.colIndex, state->delta_A.value,
            state->signed_delta_only_rows,
            state->signed_delta_only_count, workspace->Halpern_params,
            workspace->halpern_factors);
}

void enqueue_sieved_generic_empty_y_batch(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (state->signed_A_empty_count <= 0 || workspace->m <= 0) return;
    update_sieved_dictionary_empty_y_batch_kernel<
        HPRLP_NORMAL_GRAPH_BATCH_SIZE><<<
            (workspace->m + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y, nullptr,
            workspace->inverse_row_norm, state->row_fixed_shift,
            state->A.rowPtr,
            state->delta_count > 0
                ? state->delta_signed_A_nonempty_words : nullptr,
            workspace->m, workspace->Halpern_params,
            workspace->halpern_factor_batch);
}

void enqueue_sieved_signed_empty_y_batch(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (state->signed_A_empty_count <= 0) return;
    update_sieved_signed_empty_y_batch_kernel<
        HPRLP_NORMAL_GRAPH_BATCH_SIZE><<<
            (state->signed_A_empty_count + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            workspace->unit_scaled_y, workspace->inverse_row_norm,
            state->row_fixed_shift,
            state->delta_count > 0
                ? state->delta_signed_A_nonempty_words : nullptr,
            state->signed_A_rows_empty, state->signed_A_empty_count,
            workspace->Halpern_params, workspace->halpern_factor_batch);
}

void enqueue_sieved_dictionary_nonempty_y_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    const bool use_delta = state->delta_count > 0;
    const HPRLP_packed_dictionary_y_view_gpu view{
        workspace->y, workspace->AL, workspace->AU,
        workspace->y_bound_type, workspace->last_y,
        state->sieved_scaled_x_hat, workspace->inverse_row_norm,
        workspace->unit_scaled_y, state->row_fixed_shift,
        workspace->packed_state_plan,
        workspace->A_coefficient_dictionary,
        state->dictionary_A_entries_u32, state->A.rowPtr,
        workspace->A_packed_dictionary_code_bits,
        state->signed_A_rows_short_nonempty,
        state->signed_A_short_nonempty_count,
        state->signed_A_rows_medium, state->signed_A_medium_count,
        state->signed_A_rows_long, state->signed_A_long_count,
        use_delta ? state->delta_x_hat : nullptr,
        use_delta ? state->delta_lower : nullptr,
        use_delta ? state->delta_upper : nullptr,
        use_delta ? state->delta_old_mask : nullptr,
        use_delta ? state->delta_A.rowPtr : nullptr,
        use_delta ? state->delta_A.colIndex : nullptr,
        use_delta ? state->delta_A.value : nullptr,
        true};
    hprlp_enqueue_packed_dictionary_y(
        view, workspace->Halpern_params, workspace->halpern_factors,
        kSievedSignedYThreads, workspace->stream);

    if (use_delta && state->signed_delta_only_count > 0) {
        update_sieved_dictionary_delta_only_y_kernel<<<
            (state->signed_delta_only_count + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            workspace->unit_scaled_y, workspace->inverse_row_norm,
            state->row_fixed_shift, state->delta_x_hat,
            state->delta_lower, state->delta_upper,
            state->delta_old_mask, state->delta_A.rowPtr,
            state->delta_A.colIndex, state->delta_A.value,
            state->signed_delta_only_rows,
            state->signed_delta_only_count, workspace->Halpern_params,
            workspace->halpern_factors);
    }
}

void enqueue_sieved_dictionary_empty_y_batch(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (state->signed_A_empty_count <= 0 || workspace->m <= 0) return;
    update_sieved_dictionary_empty_y_batch_kernel<
        HPRLP_NORMAL_GRAPH_BATCH_SIZE><<<
            (workspace->m + kSievedVectorThreads - 1) /
                kSievedVectorThreads,
            kSievedVectorThreads, 0, workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            workspace->unit_scaled_y, workspace->inverse_row_norm,
            state->row_fixed_shift, state->A.rowPtr,
            state->delta_count > 0
                ? state->delta_signed_A_nonempty_words : nullptr,
            workspace->m, workspace->Halpern_params,
            workspace->halpern_factor_batch);
}

void enqueue_sieved_nonempty_cusparse_y_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool use_delta);

void enqueue_sieved_nonempty_y_updates_for_deferred_rows(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    if (state->use_signed_empty_row_batch) {
        enqueue_sieved_signed_nonempty_y_updates(workspace, state);
    } else if (state->use_dictionary_empty_row_batch) {
        enqueue_sieved_dictionary_nonempty_y_updates(workspace, state);
    } else if (state->use_nonempty_cusparse_y) {
        enqueue_sieved_nonempty_cusparse_y_updates(
            workspace, state, state->delta_count > 0);
    } else {
        enqueue_sieved_generic_nonempty_y_updates(
            workspace, state, state->delta_count > 0);
    }
}

void enqueue_sieved_deferred_empty_rows(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    int deferred_iterations) {
    if (!state->defer_empty_rows_to_observation ||
        deferred_iterations <= 0 || state->signed_A_empty_count <= 0 ||
        state->signed_A_rows_empty == nullptr ||
        state->deferred_empty_halpern_factors == nullptr) {
        return;
    }
    if (deferred_iterations > state->deferred_empty_halpern_capacity) {
        throw std::runtime_error(
            "deferred sieved empty-row interval exceeds factor capacity");
    }
    prepare_sieved_deferred_halpern_factors_kernel<<<
        1, 1, 0, workspace->stream>>>(
        workspace->halpern_inner,
        state->deferred_empty_halpern_factors,
        deferred_iterations);
    HPRLP_FLOAT *const scaled_y =
        (state->use_signed_factorized || state->use_packed_dictionary_x)
        ? workspace->unit_scaled_y : nullptr;
    update_sieved_deferred_empty_y_kernel<<<
        (state->signed_A_empty_count + kSievedVectorThreads - 1) /
            kSievedVectorThreads,
        kSievedVectorThreads, 0, workspace->stream>>>(
        workspace->y, workspace->AL, workspace->AU,
        workspace->y_bound_type, workspace->last_y, scaled_y,
        workspace->inverse_row_norm, state->row_fixed_shift,
        state->delta_count > 0
            ? state->delta_signed_A_nonempty_words : nullptr,
        state->signed_A_rows_empty, state->signed_A_empty_count,
        workspace->Halpern_params,
        state->deferred_empty_halpern_factors,
        deferred_iterations);
}

void enqueue_sieved_nonempty_cusparse_y_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state,
    bool use_delta) {
    CUSPARSE_spmvop_A &full = state->spmv_A;
    check_cusparse(hprlp_run_spmvop(
        full.cusparseHandle, state->nonempty_A_operation,
        &full.alpha, &full.beta, state->nonempty_x_hat_descr,
        state->nonempty_Ax_descr, state->nonempty_Ax_descr),
        "capture production nonempty sieved A SpMVOp");
    const bool parallel_delta =
        use_delta && state->use_parallel_delta_cusparse_y;
    if (parallel_delta) {
        build_unscaled_delta_input_kernel<<<
            HPRLP_NUM_BLOCKS(state->delta_count), kSievedVectorThreads, 0,
            workspace->stream>>>(
            state->parallel_delta_input, state->delta_x_hat,
            state->delta_old_mask, state->delta_lower,
            state->delta_upper, state->delta_count);
        check_cusparse(hprlp_run_spmvop(
            full.cusparseHandle, state->parallel_delta_operation,
            &full.alpha, &full.beta, state->parallel_delta_input_descr,
            state->parallel_delta_ax_descr,
            state->parallel_delta_ax_descr),
            "capture production parallel delta A SpMVOp");
    }
    HPRLP_FLOAT *const scaled_y = state->use_packed_dictionary_x
        ? workspace->unit_scaled_y : nullptr;
    if (state->defer_empty_rows_to_observation) {
        if (state->nonempty_A_count > 0) {
            update_sieved_nonempty_y_from_sieved_ax_kernel<<<
                HPRLP_NUM_BLOCKS(state->nonempty_A_count),
                kSievedVectorThreads, 0, workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU,
                workspace->y_bound_type, workspace->last_y,
                state->nonempty_Ax, state->nonempty_to_original_A,
                state->row_fixed_shift, scaled_y,
                workspace->inverse_row_norm,
                use_delta && !parallel_delta ? state->delta_input : nullptr,
                use_delta && !parallel_delta ? state->delta_x_hat : nullptr,
                use_delta && !parallel_delta ? state->delta_fixed : nullptr,
                use_delta && !parallel_delta
                    ? state->delta_A.rowPtr : nullptr,
                use_delta && !parallel_delta
                    ? state->delta_A.colIndex : nullptr,
                use_delta && !parallel_delta ? state->delta_A.value : nullptr,
                parallel_delta ? state->parallel_delta_ax : nullptr,
                use_delta ? state->delta_signed_A_nonempty_words : nullptr,
                use_delta, state->nonempty_A_count,
                workspace->Halpern_params, workspace->halpern_factors);
        }
        if (use_delta && state->signed_delta_only_count > 0) {
            update_sieved_delta_only_y_for_nonempty_cusparse_kernel<<<
                HPRLP_NUM_BLOCKS(state->signed_delta_only_count),
                kSievedVectorThreads, 0, workspace->stream>>>(
                workspace->y, workspace->AL, workspace->AU,
                workspace->y_bound_type, workspace->last_y,
                state->row_fixed_shift, scaled_y,
                workspace->inverse_row_norm,
                !parallel_delta ? state->delta_input : nullptr,
                !parallel_delta ? state->delta_x_hat : nullptr,
                !parallel_delta ? state->delta_fixed : nullptr,
                !parallel_delta ? state->delta_A.rowPtr : nullptr,
                !parallel_delta ? state->delta_A.colIndex : nullptr,
                !parallel_delta ? state->delta_A.value : nullptr,
                parallel_delta ? state->parallel_delta_ax : nullptr,
                state->signed_delta_only_rows,
                state->signed_delta_only_count,
                workspace->Halpern_params, workspace->halpern_factors);
        }
    } else if (workspace->m > 0) {
        update_sieved_full_order_y_from_sieved_ax_kernel<<<
            HPRLP_NUM_BLOCKS(workspace->m), kSievedVectorThreads, 0,
            workspace->stream>>>(
            workspace->y, workspace->AL, workspace->AU,
            workspace->y_bound_type, workspace->last_y,
            state->nonempty_Ax, state->original_to_nonempty_A,
            state->row_fixed_shift, scaled_y,
            workspace->inverse_row_norm,
            use_delta && !parallel_delta ? state->delta_input : nullptr,
            use_delta && !parallel_delta ? state->delta_x_hat : nullptr,
            use_delta && !parallel_delta ? state->delta_fixed : nullptr,
            use_delta && !parallel_delta ? state->delta_A.rowPtr : nullptr,
            use_delta && !parallel_delta ? state->delta_A.colIndex : nullptr,
            use_delta && !parallel_delta ? state->delta_A.value : nullptr,
            parallel_delta ? state->parallel_delta_ax : nullptr,
            use_delta ? state->delta_signed_A_nonempty_words : nullptr,
            use_delta, workspace->m,
            workspace->Halpern_params, workspace->halpern_factors);
    }
}

void enqueue_sieved_iteration_updates(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    const bool use_delta = state->delta_count > 0;
    enqueue_sieved_x_updates(workspace, state, use_delta);
    enqueue_sieved_y_updates(workspace, state, use_delta);
}

void enqueue_sieved_production_iteration_body(
    HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_matrix_state *state) {
    const bool use_delta = state->delta_count > 0;
    if (state->defer_empty_rows_to_observation) {
        enqueue_sieved_x_updates(workspace, state, use_delta);
        enqueue_sieved_nonempty_y_updates_for_deferred_rows(
            workspace, state);
    } else if (state->use_nonempty_cusparse_y) {
        enqueue_sieved_x_updates(workspace, state, use_delta);
        enqueue_sieved_nonempty_cusparse_y_updates(
            workspace, state, use_delta);
    } else {
        enqueue_sieved_iteration_updates(workspace, state);
    }
}
