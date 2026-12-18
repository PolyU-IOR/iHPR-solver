    LP_info_cpu device_model_dimensions{};
    if (device_handoff_active) {
        device_model_dimensions.m = reduced_device_model.m;
        device_model_dimensions.n = reduced_device_model.n;
        device_model_dimensions.A = reduced_device_model.A;
    }
    const LP_info_cpu *policy_model = device_handoff_active
        ? &device_model_dimensions : solve_model;
    HPRLP_parameters effective =
        hprlp_effective_parameters(actual_param, policy_model);
    if (hprlp_active_face()) {
        effective.use_sieved_matrix = false;
        effective.CUSPARSE_spmv = true;
    }
    hprlp_print_automatic_memory_policy(policy_model, effective);
    HPRLP_compressible_memory_mode_guard compression_guard(
        hprlp_compression_mode(effective));

#ifdef HPRLP_HAS_GPU_PRESOLVER
    if (device_handoff_active) {
        // The CPU input remains alive through postsolve. Release the original
        // GPU upload now; postsolve reloads it without a D2H backup. Only the
        // reduced model and necessary recovery state remain during HPR.
        evict_embedded_gpu_presolve_original(presolver_handle, model);
    }
#endif
    if (hprlp_face_hook)
        hprlp_face_hook->keep_reduced = gpu_run && device_handoff_active && !difference.before;
