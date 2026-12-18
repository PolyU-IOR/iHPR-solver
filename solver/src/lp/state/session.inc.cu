
    // Exactly one model representation must be supplied.  The ordinary path
    // uploads an LP_info_cpu here; the GPU-presolver path transfers ownership
    // of an already-device-resident reduced model.
    if (param->use_sieved_lambda &&
        (!std::isfinite(param->sieved_lambda_rho) ||
         param->sieved_lambda_rho < 0.0 || param->sieved_lambda_rho >= 1.0)) {
        std::cerr << "[error] sieved lambda rho must be in [0, 1)" << std::endl;
        return make_error_result("ERROR");
    }
    if (param->use_sieved_lambda &&
        (!std::isfinite(param->sieved_lambda_min_drop) ||
         param->sieved_lambda_min_drop < 0.0 || param->sieved_lambda_min_drop > 1.0)) {
        std::cerr << "[error] sieved lambda minimum drop must be in [0, 1]" << std::endl;
        return make_error_result("ERROR");
    }
    if (param->use_sieved_lambda &&
        (!std::isfinite(param->sieved_lambda_activation_tol) ||
         param->sieved_lambda_activation_tol <= 0.0)) {
        std::cerr << "[error] sieved lambda activation tolerance must be finite and positive" << std::endl;
        return make_error_result("ERROR");
    }
    if ((lp_info_cpu == nullptr) == (preloaded_lp_info_gpu == nullptr)) {
        std::cerr << "[error] Internal model handoff must provide exactly one "
                  << "host or device model" << std::endl;
        return make_error_result("ERROR");
    }
    if (param->check_iter <= 0 || param->max_iter < 0 ||
        !std::isfinite(param->stop_tol) || param->stop_tol <= 0 ||
        std::isnan(param->time_limit) || param->time_limit < 0) {
        std::cerr << "[error] Invalid iteration, tolerance or time parameter\n";
        return make_error_result("ERROR");
    }

    // Print startup banner
    print_solver_banner();

    // Print parameters
    print_solver_parameters(param);
    const bool use_best_sigma =
        hprlp_environment_flag_enabled("HPRLP_USE_BEST_SIGMA", true);

    // Device selection is outside the setup phase.
    initialize_device(param->device_number);

    HPRLP_time phase_times;
    phase_times.presolve_time = presolve_time;

    // Setup includes model transfer, structural selection, and workspace allocation.
    const auto t_start_setup = time_now();
    LP_info_gpu uploaded_lp_info_gpu{};
    LP_info_gpu &lp_info_gpu = preloaded_lp_info_gpu != nullptr
        ? *preloaded_lp_info_gpu : uploaded_lp_info_gpu;
    auto setup_model_cleanup = hprlp::make_scope_exit([&] {
        free_lp_info_on_error(&lp_info_gpu);
    });
    if (preloaded_lp_info_gpu == nullptr) {
        if(gpu_run) hprlp::row_sparsify::upload_raw_device(lp_info_cpu,&lp_info_gpu);
        else copy_lpinfo_to_device(lp_info_cpu, &lp_info_gpu);
    }
    // Start total_time after the first successful CPU-to-GPU model transfer.
    // GPU presolve supplies an earlier boundary; ordinary and CPU-presolved
    // paths establish it here after their only model upload.
    if (first_device_ready == std::chrono::steady_clock::time_point{}) {
        first_device_ready = time_now();
    }
    const HPRLP_FLOAT total_time_offset =
        param->use_presolve && param->presolver == HPRLP_PRESOLVER_PSLP
        ? presolve_time : 0.0;
    auto reported_total_time = [&]() {
        return total_time_offset + time_since(first_device_ready);
    };

    // Startup reductions belong to GPU-Preprocessor. This is preparation of
    // the already reduced model, with no second row transformation here.
    if(gpu_run && !lp_info_gpu.AT) hprlp::row_sparsify::prepare_resident_model(&lp_info_gpu);

    if (preloaded_lp_info_gpu) hprlp_repair_reduced_row_bounds(lp_info_gpu);
    auto scaling_selection = hprlp_select_scaling(lp_info_gpu, param);
    const auto &scaling_parameters = scaling_selection.parameters;
    const bool use_extended_rms = scaling_selection.extended_rms;
    const bool preserve_rms_order = scaling_selection.preserve_rms_order;

    Scaling_info scaling_info{};
    auto setup_scaling_cleanup = hprlp::make_scope_exit([&] {
        free_scaling_info(&scaling_info);
    });
    HPRLP_workspace_gpu workspace{};
    auto setup_workspace_cleanup = hprlp::make_scope_exit([&] {
        free_workspace_on_error(&workspace);
    });
    workspace.m = lp_info_gpu.m;
    workspace.n = lp_info_gpu.n;
    allocate_memory(&workspace, &lp_info_gpu);
    HPRLP_progress_monitor_gpu progress_monitor;
    HPRLP_row_sieving_state *row_sieving = nullptr;
    HPRLP_sieving_dispatch_state *sieving_dispatch = nullptr;
    HPRLP_sieving_direction sieving_direction = HPRLP_sieving_direction::Columns;
    HPRLP_sieving_direction_lock sieving_direction_lock;
    bool row_epoch_candidate_ready = false;
    cudaDeviceSynchronize();
    phase_times.setup_time = time_since(t_start_setup);

