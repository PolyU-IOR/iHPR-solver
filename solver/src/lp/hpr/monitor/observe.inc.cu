        // The legacy residuals belong to the working LP. The unscaled lifted
        // residuals are available only after recovery, in the Check row.
        if (auto c=ihpr_console::active; c&&c->config.level>=2)
            c->sample("HPR",hpr_base+iter-projections);

        const bool sieved_active_at_loop_start =
            param->use_sieved_matrix &&
            (sieving_direction == HPRLP_sieving_direction::Rows
                ? hprlp_row_sieving_active(row_sieving)
                : hprlp_sieved_matrix_active(&workspace));
        HPRLP_experiment_phase_timing &loop_timing =
            sieved_active_at_loop_start
            ? sieved_timing : pre_sieved_timing;

        const bool time_limit_due = time_since(t_start_solve) >= param->time_limit;
        bool periodic_check = iter >= param->max_iter ||
            (iter % param->check_iter == 0);
        const bool progress_due = !use_motion && progress_monitor_enabled && iter > 0 &&
                                  iter % HPRLP_PROGRESS_MONITOR_INTERVAL == 0;
        bool print_flag = ((iter % step(iter) == 0) ||
                            (iter == param->max_iter) ||
                            time_limit_due);

        // Scheduled checks materialize their own normal pair. A time limit
        // between checks returns the last checked normal output, without a
        // replay, a hidden extra iteration, or a permanent snapshot allocation.
        const bool observe = previous_pair_materialized &&
            (periodic_check || print_flag || progress_due);
        if (progress_due && observe) {
            const auto stage_started = experiment_stage_start();
            hprlp_queue_progress_sample(&progress_monitor, &workspace);
            experiment_stage_finish(loop_timing.progress, stage_started);
        }
        if (periodic_check) {
            monitor_signed_zero_skip_backend(&workspace);
        }
        // Batch the restart-gap computation with the residual fetch (iter > 0 only).
        bool compute_gap = !use_motion && (periodic_check && iter > 0 && previous_pair_normal);

        bool direction_sample_queued = false;
        if (observe) {
            // Like progress samples and restart-gap reductions, direction
            // counts share the residual fetch's existing stream completion.
            // Only complete normal bars are sampled, never initial or sieved
            // state. If this observation stops the solve, cleanup retires the
            // unconsumed sample; no subsequent membership history is used.
            if (sieving_dispatch && iter > 0 && previous_pair_normal)
                direction_sample_queued = hprlp_queue_sieving_dispatch(
                    sieving_dispatch, &workspace, iter);
            const auto stage_started = experiment_stage_start();
            compute_residuals(&workspace, &lp_info_gpu, &scaling_info, &residuals, iter,
                              &restart_info, compute_gap);    // KKT residuals + optional gap
            experiment_stage_finish(loop_timing.residual, stage_started);
            residuals.is_updated = true;
            last_residual_iteration = iter;

        }
        else {
            residuals.is_updated = false;
        }

        if (progress_due && observe) {
            const auto stage_started = experiment_stage_start();
            hprlp_finalize_progress_sample(&progress_monitor, &workspace);
            experiment_stage_finish(loop_timing.progress, stage_started);
        }
        if (periodic_check && progress_due && observe) {
            update_phase2_control(&control_state, progress_monitor.metrics,
                                  residuals, iter, param);
        } else if (iter == 0 && std::isfinite(residuals.err_Rp_org_bar)) {
            control_state.phase2_primal_reference =
                std::max(std::abs(residuals.err_Rp_org_bar), 1e-12);
        }

