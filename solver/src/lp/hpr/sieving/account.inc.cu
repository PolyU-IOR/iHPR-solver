        // Once either engine contributes to a pair, this solve cannot use the
        // other axis, even across restarts or periods of full-matrix fallback.
        // A sieved metric is already a contribution from the selected axis,
        // even when the same normal pair still executes full matrix products.
        if (param->use_sieved_matrix && (sieved_pair_used ||
            workspace.sieved_lambda_engaged)) {
            if (sieving_direction_lock.record_use(sieving_direction) && param->print_debug_info) {
                std::cout << "[sieving direction lock] iter=" << iter
                          << " direction=" << hprlp_sieving_direction_name(sieving_direction)
                          << " reason=" << (sieved_pair_used ? "sieved" : "sieved_lambda") << '\n';
            }
        }

        update_unit_coltile_backend_from_zero_density(
            &workspace, param, iter + iterations_advanced);

        if (experiment_timing_enabled &&
            ((sieved_active && !sieved_active_at_loop_start) ||
             (iter > 0 && iter % 100000 == 0))) {
            print_experiment_timing(iter);
        }

        if (algorithm_trace.file.is_open()) {
            for (int pair = 1; pair <= iterations_advanced; ++pair)
                algorithm_trace.pair(iter + pair, restart_info.inner + pair - 1,
                    sieved_pair_used ? "sieved" : previous_pair_materialized ? "normal" : "full-fast",
                    sieving_direction == HPRLP_sieving_direction::Rows,
                    sieving_direction == HPRLP_sieving_direction::Rows
                        ? hprlp_get_row_sieving_view(row_sieving).retained_rows
                        : hprlp_sieving_free_columns(&workspace),
                    workspace.sigma, workspace.iteration_lambda, workspace.lambda_max,
                    ordinary_restart ? restart_info.restart_flag : metric_repair_restart ? -1 : 0,
                    control_state.phase2_identified);
        }
