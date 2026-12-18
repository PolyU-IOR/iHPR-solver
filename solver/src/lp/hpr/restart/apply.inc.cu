        // update sigma
        const auto log_sigma = workspace.sigma;
        update_sigma(&restart_info, &workspace, &residuals, param, use_best_sigma);

        // Flush the old sieved state before installing a new anchor. A
        // repaired global estimate needs its own epoch, but does not by itself
        // trigger sigma controls or change the direction selection.
        const bool ordinary_restart = restart_info.restart_flag > 0;
        const bool metric_repair_restart = param->use_sieved_matrix &&
            workspace.lambda_max != epoch_global_lambda;
        const bool restart_applied = ordinary_restart || metric_repair_restart;
        if (auto c = ihpr_console::active) {
            if (restart_applied) c->restart(hpr_base+iter-projections, ordinary_restart ? "periodic control" :
                                           "metric repair", log_sigma, workspace.sigma);
            else if (c->detailed() && log_sigma != workspace.sigma)
                c->note(ihpr_console::Text("  Step change  Iter %lld   Sigma %.6g -> %.6g",
                                          hpr_base+iter-projections,log_sigma,workspace.sigma));
        }
        if (restart_applied && param->use_sieved_matrix)
            hprlp_flush_sieved_matrix_state(&workspace);
        if (metric_repair_restart && !ordinary_restart) {
            restart_info.restart_flag = 1;
            do_restart(&workspace, &restart_info);
            upload_halpern_restart_params(&workspace, &restart_info);
            restart_info.restart_flag = 0;
        } else {
            do_restart(&workspace, &restart_info);
        }
        if (restart_applied) {
            hprlp_restart_sieved_lambda_epoch(&workspace, iter);
            if (param->use_sieved_matrix) {
                const auto previous_direction = sieving_direction;
                if (ordinary_restart) {
                    const auto candidate = hprlp_get_sieving_dispatch_snapshot(sieving_dispatch);
                    sieving_direction = sieving_direction_lock.choose(candidate, sieving_direction);
                    row_epoch_candidate_ready = candidate.valid && candidate.row_ready;
                }
                if (sieving_direction == HPRLP_sieving_direction::Rows) {
                    hprlp_suspend_sieving_epoch(&workspace);
                    if (!row_sieving)
                        row_sieving = hprlp_create_row_sieving(&workspace);
                } else {
                    hprlp_prepare_sieving_epoch(&workspace);
                }
                if (row_sieving) hprlp_reset_row_sieving(row_sieving, &workspace);
                if (param->print_debug_info) {
                    const auto candidate = hprlp_get_sieving_dispatch_snapshot(sieving_dispatch);
                    std::cout << "[sieving direction] iter=" << iter
                              << " epoch=" << workspace.sieved_lambda_epoch
                              << " previous=" << hprlp_sieving_direction_name(previous_direction)
                              << " selected=" << hprlp_sieving_direction_name(sieving_direction)
                              << " candidate_valid=" << candidate.valid
                              << " candidate_iter=" << candidate.iteration
                              << " column_ratio=" << candidate.column_ratio
                              << " row_ratio=" << candidate.row_ratio
                              << " column_ready=" << candidate.column_ready
                              << " row_ready=" << candidate.row_ready
                              << " direction_locked=" << sieving_direction_lock.locked
                              << " metric_repair=" << metric_repair_restart << '\n';
                }
            }
            epoch_metric_pending = true;
            epoch_global_lambda = workspace.lambda_max;
            epoch_first_iteration = iter;
        }
        if (restart_info.restart_flag == HPRLP_SIGMA_REBALANCE_RESTART_FLAG) {
            control_state.phase2_identified = false;
            control_state.phase2_confirmations = 0;
            control_state.phase2_age_checks = 0;
            control_state.phase2_entry_primal =
                std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
        }


        workspace.check = ((iter + 1) % param->check_iter == 0 ||
                           restart_info.inner == 0 || iter + 1 >= param->max_iter);
        workspace.check = workspace.check ||
            (iter + 1) % step(iter + 1) == 0;
        workspace.check = workspace.check || (progress_monitor_enabled &&
            (iter + 1) % HPRLP_PROGRESS_MONITOR_INTERVAL == 0);

