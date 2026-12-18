    // The resident GPU route must not scan host coefficients for diagnostics.
    if (!gpu_run || actual_param->presolver != HPRLP_PRESOLVER_GPU)
        print_numerical_ranges(model, "before presolve");

    LP_info_cpu reduced_model{};
    LP_info_gpu reduced_device_model{};
    void *presolver_handle = nullptr;
    const bool use_gpu_presolver =
        actual_param->presolver == HPRLP_PRESOLVER_GPU;
    HPRLP_FLOAT presolve_time = 0.0;
    HPRLP_FLOAT folding_time = 0.0;
    std::chrono::steady_clock::time_point first_device_ready{};
    bool presolve_ok = false;
    bool device_handoff_active = false;
    auto presolver_cleanup = hprlp::make_scope_exit([&] {
        if (!presolver_handle) return;
        if (use_gpu_presolver) {
#ifdef HPRLP_HAS_GPU_PRESOLVER
            free_embedded_gpu_presolver(presolver_handle);
#endif
        } else {
            free_embedded_pslp_presolver(presolver_handle);
        }
        presolver_handle = nullptr;
    });
    auto reduced_cpu_cleanup = hprlp::make_scope_exit([&] {
        free_lp_info_cpu(&reduced_model);
    });
    auto reduced_device_cleanup = hprlp::make_scope_exit([&] {
        free_lp_info_on_error(&reduced_device_model);
    });
