    // ### Initialization ###
    HPRLP_residuals residuals;
    if (scaling_info.norm_b > 1e-8 && scaling_info.norm_c > 1e-8) {
        workspace.sigma = scaling_info.norm_b / scaling_info.norm_c;
    } else {
        workspace.sigma = 1.0;
    }
    if (std::isfinite(param->fixed_sigma) && param->fixed_sigma > 0.0) {
        workspace.sigma = param->fixed_sigma;
    }
    if (!representable_iteration_metric()) {
        std::cerr << "[error] Initial sigma/lambda cannot be represented by the update kernels\n";
        return fail_without_solution(0);
    }
    HPRLP_restart restart_info = {};
    restart_info.best_sigma = workspace.sigma;
    restart_info.restart_flag = 0;
    restart_info.first_restart = true;
    HPRLP_control_state control_state =
        hprlp_initialize_control_state(param->check_iter);
    const bool progress_monitor_enabled = param->enable_progress_monitor ||
        param->use_progress_restart_guard;

    reset_halpern_runtime_params(&workspace);

    const auto t_start_backend_analysis = time_now();
    autotune_custom_update_backends(
        &workspace, &lp_info_gpu, &scaling_info, param);
    cudaDeviceSynchronize();
    if (progress_monitor_enabled) {
        hprlp_initialize_progress_monitor(&progress_monitor, &workspace);
    }
    if (param->use_sieved_matrix) {
        hprlp_initialize_sieved_matrix_state(&workspace);
        hprlp_prepare_sieving_epoch(&workspace);
        sieving_dispatch = hprlp_create_sieving_dispatch(&workspace);
    }
    phase_times.analyze_time += time_since(t_start_backend_analysis);

    const bool compressible_memory_requested =
        hprlp_compressible_memory_requested();
    std::cout << "Compressible GPU memory: requested="
              << (compressible_memory_requested ? "yes" : "no")
              << " active_allocations="
              << hprlp_compressible_allocation_count()
              << " device_supported="
              << (hprlp_device_supports_compression() ? "yes" : "no")
              << " (enabled by default; set "
                 "HPRLP_ENABLE_COMPRESSIBLE_MEMORY=0 to disable)"
              << std::endl;

    std::cout << "Setup (copy and allocation) time = " << std::fixed
              << std::setprecision(2) << phase_times.setup_time
              << " seconds" << std::endl;
    std::cout << "Scaling time = " << std::fixed << std::setprecision(2)
              << phase_times.scaling_time << " seconds" << std::endl;
    std::cout << "Analyze time = " << std::fixed << std::setprecision(2)
              << phase_times.analyze_time << " seconds" << std::endl;
    std::cout << "ESTIMATING MAXIMUM EIGENVALUE time = " << std::fixed
              << std::setprecision(2) << phase_times.power_iteration_time
              << " seconds" << std::endl;

    HPRLP_results output;
    output.timing = phase_times;
    output.presolve_time = presolve_time;
    output.folding_time = folding_time;
    bool first_4 = true;
    bool first_6 = true;
    bool first_8 = true;
    const bool experiment_timing_enabled =
        param->use_sieved_matrix &&
        hprlp_environment_flag_enabled("HPRLP_PROFILE_SIEVED");
    HPRLP_experiment_phase_timing pre_sieved_timing;
    HPRLP_experiment_phase_timing sieved_timing;
    int last_experiment_timing_print = -1;
    auto print_experiment_timing = [&](int iteration) {
        if (!experiment_timing_enabled ||
            iteration == last_experiment_timing_print) return;
        last_experiment_timing_print = iteration;
        std::cout << "Sieved experimental timing through iteration "
                  << iteration << ":\n";
        print_experiment_phase_timing("pre-sieved", pre_sieved_timing);
        print_experiment_phase_timing("sieved-active", sieved_timing);
        hprlp_print_sieved_matrix_profile(&workspace);
        std::cout << std::flush;
    };
    auto experiment_stage_start = [&]() {
        if (experiment_timing_enabled) {
            CUDA_CHECK(cudaStreamSynchronize(workspace.stream));
        }
        return time_now();
    };
    auto experiment_stage_finish = [&](
        HPRLP_experiment_stage_timing &stage,
        std::chrono::steady_clock::time_point started) {
        if (!experiment_timing_enabled) return;
        CUDA_CHECK(cudaStreamSynchronize(workspace.stream));
        stage.calls += 1;
        stage.seconds += time_since(started);
    };

    std::cout << " iter     errRp        errRd         p_obj            d_obj          gap         sigma       time\n" << std::flush;

    HPRLP_algorithm_trace algorithm_trace;
    bool previous_pair_normal = false;
    bool previous_pair_materialized = true;
    int last_materialized_iteration = 0;
    int last_residual_iteration = -1;
    bool epoch_metric_pending = true;
    HPRLP_FLOAT epoch_global_lambda = workspace.lambda_max;
    int epoch_first_iteration = 0;
    int first_row_sieved_iteration = -1;
    if (param->print_debug_info) {
        std::cout << "[sieving] controller=always_accept schedule=v014 restart=enabled\n";
        if (param->use_sieved_matrix)
            std::cout << "[sieving] direction_policy=restart_epoch initial=columns "
                         "direction_scope=solve lock_on=first_use "
                         "column_algorithm=3.1 row_algorithm=11.2 "
                         "row_metric=sieved_or_global k0=0 nested_sets=true\n";
    }
    auto select_epoch_metric = [&](bool first, bool mask_changed, int iteration) {
        if (!first && !mask_changed && !(workspace.sieved_lambda_engaged &&
            workspace.iteration_lambda != workspace.lambda_max &&
            !hprlp_sieved_matrix_active(&workspace))) return true;
        return hprlp_update_epoch_sieved_lambda(
            &workspace, param, &residuals, iteration, first);
    };
