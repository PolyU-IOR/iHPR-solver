    // A failed metric can occur before iteration setup or between X and
    // Y. Neither case has a complete new pair to collect. Return an explicit
    // empty error result and release every owner already initialized here.
    auto fail_without_solution = [&](int completed_pairs) {
        record_hpr(completed_pairs);
        HPRLP_results failed = make_error_result("ERROR");
        failed.iter = completed_pairs;
        failed.primal_obj = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
        failed.residuals = std::numeric_limits<HPRLP_FLOAT>::infinity();
        failed.gap = std::numeric_limits<HPRLP_FLOAT>::infinity();
        failed.timing = phase_times;
        failed.timing.solve_time = time_since(t_start_solve);
        failed.timing.total_time = reported_total_time();
        failed.time = failed.timing.solve_time;
        failed.presolve_time = presolve_time;
        failed.folding_time = folding_time;
        print_solution_summary(failed, {});
        auto release = [](auto action) {
            // Keep releasing independent owners if a CUDA failure also makes
            // one owner's synchronization fail. Never turn it into success.
            try {
                action();
            } catch (const std::exception &error) {
                std::cerr << "[error] Cleanup after failed iteration: "
                          << error.what() << '\n';
            }
        };
        release([&]() { hprlp_free_progress_monitor(&progress_monitor); });
        release([&]() { hprlp_destroy_row_sieving(row_sieving, &workspace); });
        release([&]() { hprlp_destroy_sieving_dispatch(sieving_dispatch, &workspace); });
        release([&]() { hprlp_free_sieved_matrix_state(&workspace); });
        release([&]() { hprlp_free_pair_observation(&workspace); });
        release([&]() { free_workspace(&workspace); });
        release([&]() { free_scaling_info(&scaling_info); });
        release([&]() { free_lp_info(&lp_info_gpu); });
        return failed;
    };
    auto representable_iteration_metric = [&]() {
        const HPRLP_FLOAT product = workspace.sigma * workspace.iteration_lambda;
        return std::isfinite(workspace.sigma) && workspace.sigma > 0.0 &&
            std::isfinite(workspace.iteration_lambda) && workspace.iteration_lambda > 0.0 &&
            std::isfinite(product) && product > 0.0 &&
            std::isfinite(1.0 / product) && std::isfinite(1.0 / workspace.sigma);
    };
    cudaDeviceSynchronize();
    phase_times.power_iteration_time = time_since(t_start_power_iteration);

