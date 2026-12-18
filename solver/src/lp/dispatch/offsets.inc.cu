    // Use default parameters if param is NULL
    HPRLP_parameters requested = param ? *param : HPRLP_parameters{};
    const HPRLP_parameters *actual_param = &requested;
    if (!actual_param->print_debug_info && model->A) {
        std::cout << "Original Model: nRow = " << model->m
                  << ", nCol = " << model->n
                  << ", nnz = " << model->A->numElements << std::endl;
    }

    const bool wide_source =
        hprlp_sparse_has_64bit_offsets(model->A);
    bool wide_presolve_supported = false;
#ifdef HPRLP_HAS_GPU_PRESOLVER
    wide_presolve_supported = actual_param->presolver == HPRLP_PRESOLVER_GPU &&
        embedded_gpu_presolver_supports_wide();
#endif
    const bool bypass_wide_presolve = wide_source && !wide_presolve_supported;
    if (bypass_wide_presolve && actual_param->use_presolve &&
        actual_param->presolver != HPRLP_PRESOLVER_NONE) {
        std::cerr << "[warning] The selected presolver build requires int32 CSR positions; "
                  << "solving the original model without presolve.\n";
    }
