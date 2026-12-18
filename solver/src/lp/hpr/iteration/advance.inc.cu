        int iterations_advanced = 1;
        bool sieved_pair_used = false;
        const bool can_batch_updates =
            static_cast<long long>(iter) + HPRLP_NORMAL_GRAPH_BATCH_SIZE <=
                static_cast<long long>(param->max_iter) &&
            !workspace.check &&
            static_cast<long long>(iter) +
                    HPRLP_NORMAL_GRAPH_BATCH_SIZE <
                param->max_iter &&
            hprlp_can_batch_normal_updates(
                static_cast<long long>(iter),
                HPRLP_NORMAL_GRAPH_BATCH_SIZE,
                param->check_iter) &&
            (!progress_monitor_enabled || hprlp_can_batch_normal_updates(
                static_cast<long long>(iter),
                HPRLP_NORMAL_GRAPH_BATCH_SIZE,
                HPRLP_PROGRESS_MONITOR_INTERVAL)) &&
            time_since(t_start_solve) + 0.01 < param->time_limit;
        if (row_epoch && (epoch_metric_pending || workspace.check)) {
            const auto stage_started = experiment_stage_start();
            const bool allow_sieved = row_epoch_candidate_ready &&
                std::isfinite(residuals.KKTx_and_gap_org_bar) &&
                residuals.KKTx_and_gap_org_bar >= 0.0;
            const bool require_small_support = residuals.KKTx_and_gap_org_bar >= 1e-2;
            if (param->use_sieved_lambda && param->sieved_lambda_rho > 0.0 &&
                (epoch_metric_pending || workspace.sieved_lambda_engaged)) {
                // Algorithm 11.2: zero-anchor eligibility is determined by
                // this pair's full v=A*x_hat before selecting its Y metric.
                // The estimator owns separate vectors and leaves v intact.
                update_zx_check_gpu(&workspace);
                compute_y_check_product_gpu(&workspace);
                hprlp_row_sieving_before_normal_y(row_sieving, &workspace,
                    param, &residuals, iter - epoch_first_iteration, allow_sieved,
                    require_small_support);
                if (!representable_iteration_metric())
                    return fail_without_solution(iter);
                upload_halpern_iter_params_if_needed(&workspace);
                update_y_check_from_product_gpu(&workspace);
                advance_halpern_factors(&workspace);
                hprlp_row_sieving_finish_normal(row_sieving, &workspace);
            } else {
                // A global-only epoch retains the original full graph. Both
                // paths refresh paired backend caches before any full fallback.
                launch_check_cuda_graph(&workspace);
                hprlp_row_sieving_after_normal(row_sieving, &workspace,
                    iter - epoch_first_iteration, allow_sieved, require_small_support);
            }
            epoch_metric_pending = false;
            previous_pair_normal = true;
            previous_pair_materialized = true;
            last_materialized_iteration = iter + 1;
            if (param->print_debug_info) {
                const auto view = hprlp_get_row_sieving_view(row_sieving);
                std::cout << "[row-sieving] normal_iter=" << iter
                          << " epoch=" << workspace.sieved_lambda_epoch
                          << " k=" << iter - epoch_first_iteration
                          << " retained=" << view.retained_rows
                          << " active=" << view.active
                          << " lambda=" << std::setprecision(17)
                          << workspace.iteration_lambda << '\n';
            }
            experiment_stage_finish(loop_timing.full_check_update, stage_started);
        } else if (row_epoch && sieved_active) {
            if (first_row_sieved_iteration < 0) first_row_sieved_iteration = iter;
            previous_pair_normal = false;
            previous_pair_materialized = false;
            iterations_advanced = hprlp_launch_row_sieving(row_sieving, &workspace,
                can_batch_updates ? HPRLP_NORMAL_GRAPH_BATCH_SIZE : 1);
            sieved_pair_used = iterations_advanced > 0;
        } else if (!row_epoch && (epoch_metric_pending || workspace.check || (!sieved_active &&
                               !hprlp_sieving_full_graph_allowed(&workspace)))) {
            const auto stage_started = experiment_stage_start();
            if (sieved_active) hprlp_flush_sieved_matrix_state(&workspace);
            // Algorithm 3.1 within this restart epoch. This split is essential:
            // the newly released columns determine THIS pair's Y metric.
            const bool track = hprlp_sieving_has_fixed(&workspace);
            if (!epoch_metric_pending && !track && !workspace.sieved_lambda_engaged) {
                launch_check_cuda_graph(&workspace);
                hprlp_sync_sieved_matrix_state_from_full(&workspace);
            } else {
                update_zx_check_gpu(&workspace);
                const bool first_pair = epoch_metric_pending;
                bool mask_changed = false;
                if (first_pair) {
                    hprlp_sieving_finish_epoch_after_x(&workspace);
                    // Exactly one consumption of this fresh checkpoint.
                    // The initial diagnostic is not a fresh normal checkpoint.
                    // Like Note's initial eligible=false, epoch zero stays full.
                    if (param->use_sieved_matrix) {
                        const auto maintenance_started = experiment_stage_start();
                        hprlp_update_sieved_matrix_mode(&workspace, &lp_info_gpu,
                            &scaling_info, param, &residuals, iter,
                            residuals.is_updated && iter > 0,
                            workspace.check,
                            hprlp_get_sieving_dispatch_snapshot(sieving_dispatch).column_ready);
                        experiment_stage_finish(loop_timing.mode_maintenance,
                                                maintenance_started);
                        if (param->print_debug_info)
                            std::cout << "[sieving admission] epoch="
                                      << workspace.sieved_lambda_epoch
                                      << " iter=" << iter << " k=0 admitted="
                                      << hprlp_sieved_matrix_active(&workspace)
                                      << " free=" << hprlp_sieving_free_columns(&workspace)
                                      << '\n';
                    }
                } else {
                    mask_changed = hprlp_sieving_after_normal_x(&workspace);
                    // Extend B before this same pair's metric; gather the
                    // completed X/Y state only after the Y update below.
                    hprlp_sieving_prepare_normal_operator(&workspace);
                }
                if (!select_epoch_metric(first_pair, mask_changed, iter)) {
                    std::cerr << "[error] Failed to select the sieved iteration metric\n";
                    return fail_without_solution(iter);
                }
                epoch_metric_pending = false;
                if (first_pair && param->print_debug_info) {
                    std::cout << "[sieving] epoch=" << workspace.sieved_lambda_epoch
                              << " start_iter=" << iter << " k0=0 sigma="
                              << std::setprecision(17) << workspace.sigma
                              << " lambda_initial=" << workspace.iteration_lambda
                              << " global=" << workspace.lambda_max << '\n';
                }
                if (!representable_iteration_metric())
                    return fail_without_solution(iter);
                upload_halpern_iter_params_if_needed(&workspace);
                update_y_check_gpu(&workspace);
                advance_halpern_factors(&workspace);
                hprlp_sync_sieved_matrix_state_from_full(&workspace);
            }
            hprlp_sieving_release_unprofitable(&workspace);
            previous_pair_normal = true;
            previous_pair_materialized = true;
            last_materialized_iteration = iter + 1;
            if (param->print_debug_info && (workspace.check ||
                iter == epoch_first_iteration)) {
                std::cout << "[sieving] normal_iter=" << iter
                          << " epoch=" << workspace.sieved_lambda_epoch
                          << " k=" << iter - epoch_first_iteration
                          << " accepted=1 free=" << hprlp_sieving_free_columns(&workspace)
                          << " lambda=" << std::setprecision(17)
                          << workspace.iteration_lambda << '\n';
            }
            experiment_stage_finish(loop_timing.full_check_update, stage_started);
        } else if (sieved_active) {
            previous_pair_normal = false;
            previous_pair_materialized = false;
            iterations_advanced = hprlp_launch_sieved_matrix_iterations(
                &workspace, iter, restart_info.restart_flag,
                can_batch_updates ? HPRLP_NORMAL_GRAPH_BATCH_SIZE : 1);
            sieved_pair_used = iterations_advanced > 0;
        } else {
            previous_pair_normal = true;
            previous_pair_materialized = false;
            iterations_advanced=launch_normal_cuda_graph_or_direct(&workspace,can_batch_updates);
        }

