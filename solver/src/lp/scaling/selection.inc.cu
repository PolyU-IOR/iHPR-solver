HPRLP_scaling_selection hprlp_select_scaling(LP_info_gpu &lp_info_gpu, const HPRLP_parameters *param) {
    // Inspect the actual GPU model after native folding/presolve or fallback.
    // Keep this decision local to this solve; never set a process-wide selector.
    const bool structure_aware = hprlp_environment_flag_enabled(
        "HPRLP_STRUCTURE_AWARE_SCALING", true);
    bool use_extended_rms = false;
    bool preserve_rms_order = false;
    HPRLP_parameters scaling_parameters = *param;
    if (structure_aware && hprlp::rms::virtual_dimensions_supported(lp_info_gpu.m, lp_info_gpu.n)) {
        const auto screen = cr_aware::detect(&lp_info_gpu);
        if (param->print_debug_info) cr_aware::print_report(screen);
        if (std::strcmp(screen.reason, "invalid_input") == 0) {
            throw std::runtime_error("Structure-aware scaling received an invalid GPU model");
        }
        use_extended_rms = screen.skip_cr;
        // Preserve the established stencil convergence trajectory.
        preserve_rms_order = screen.skip_cr;
        if (!use_extended_rms && hprlp_environment_flag_enabled(
                "HPRLP_EXPERIMENTAL_RMS_SELECTOR", true)) {
            const auto extension = hprlp::iteration_rms::detect(&lp_info_gpu);
            if (param->print_debug_info)
                hprlp::iteration_rms::print_report(extension);
            use_extended_rms = extension.selected;
        }
        if (param->print_debug_info) {
            std::printf("STRUCTURE_SCALING_MATRIX {\"m\":%d,\"n\":%d}\n",
                        lp_info_gpu.m, lp_info_gpu.n);
            std::printf("STRUCTURE_SCALING_ROUTE %s\n",
                        use_extended_rms ? "extended_rms10_pc1_bc" : "native");
        }
        if (use_extended_rms) {
            scaling_parameters.use_CR_scaling = false;
            scaling_parameters.use_Ruiz_scaling = false;
            scaling_parameters.use_Pock_Chambolle_scaling = false;
            scaling_parameters.use_bc_scaling = true;
        }
    } else if (structure_aware && param->print_debug_info) {
        std::printf("STRUCTURE_SCALING_ROUTE native (extended RMS dimension limit)\n");
    }

    return {scaling_parameters, use_extended_rms, preserve_rms_order};
}

static void compute_maximum_eigenvalue(HPRLP_workspace_gpu *ws) {
    double lambda_max = power_method_cusparse(ws, 5000, 1e-4) * 1.01;
    ws->lambda_max = lambda_max;
    ws->iteration_lambda = lambda_max;
}
