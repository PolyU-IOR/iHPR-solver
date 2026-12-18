static bool hprlp_environment_flag_enabled(const char *name, bool fallback = false) {
    const char *value = std::getenv(name);
    if (value == nullptr) return fallback;
    return std::strcmp(value, "0") != 0 &&
        std::strcmp(value, "false") != 0 &&
        std::strcmp(value, "FALSE") != 0;
}



static bool hprlp_auto_policy_uses_sieved_matrix(
        const LP_info_cpu *model) {
    if (model == nullptr) return false;
    return hprlp_auto_policy_uses_sieved_matrix(model->m, model->n);
}

static HPRLP_parameters hprlp_effective_parameters(
        const HPRLP_parameters *parameters,
        const LP_info_cpu *solve_model) {
    HPRLP_parameters effective =
        parameters != nullptr ? *parameters : HPRLP_parameters{};
    if (effective.auto_sieved_compression_policy) {
        effective.use_sieved_matrix =
            hprlp_auto_policy_uses_sieved_matrix(solve_model);
    }
    if (solve_model && solve_model->A &&
        hprlp_sparse_has_64bit_offsets(solve_model->A)) {
        effective.use_presolve = false;
        effective.presolver = HPRLP_PRESOLVER_NONE;
        // A very large dense state makes autotune's saved state expensive.
        // Moderate-dimension wide matrices can safely probe the 64-bit CSR
        // fused kernels; larger dimensions use cuSPARSE.
        constexpr int kWideFusedMaximumDimension = 1000000;
        if (solve_model->m > kWideFusedMaximumDimension ||
            solve_model->n > kWideFusedMaximumDimension)
            effective.CUSPARSE_spmv = true;
    }
    return effective;
}


