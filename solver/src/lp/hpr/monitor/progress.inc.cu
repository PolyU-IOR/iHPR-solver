        if (!use_motion && periodic_check && (iter == 0 || normal_observation)) {
            const HPRLP_progress_metrics progress = progress_due
                ? progress_monitor.metrics : HPRLP_progress_metrics{};
            apply_periodic_control(&control_state, progress, &restart_info,
                                   &workspace, residuals, iter, param, status,
                                   use_best_sigma);
        } else {
            restart_info.restart_flag = 0;
        }
        if (direction_sample_queued && normal_observation && status == "CONTINUE") {
            // Selection hints only: mathematical masks remain engine-owned.
            hprlp_finalize_sieving_dispatch(sieving_dispatch, &workspace,
                residuals.KKTx_and_gap_org_bar, iter);
        }

        // Capture the solve interval when the stopping condition is checked.
        const HPRLP_FLOAT solve_elapsed_at_check =
            std::chrono::duration<HPRLP_FLOAT>(
                time_now() - t_start_solve).count();

        if (print_flag || status != "CONTINUE") {
            std::cout << std::setw(5) << iter << "    "
                      << std::scientific << std::setprecision(2)
                      << residuals.err_Rp_org_bar << "    "
                      << residuals.err_Rd_org_bar << "    "
                      << std::scientific << std::setprecision(6) << std::showpos << residuals.primal_obj_bar << "    "
                      << residuals.dual_obj_bar << "    "
                      << std::scientific << std::setprecision(2) << std::noshowpos << residuals.rel_gap_bar << "    "
                      << workspace.sigma << "      "
                      << std::fixed << std::setprecision(2)
                      << reported_total_time() << "\n" << std::flush;
        }

        if (normal_observation && first_4 && residuals.KKTx_and_gap_org_bar < 1e-4) {
            output.iter4 = iter;
            output.time4 = solve_elapsed_at_check;
            first_4 = false;
            std::cout << "Residual < 1e-4 at iter = " << iter << "\n" << std::flush;
        }
        if (normal_observation && first_6 && residuals.KKTx_and_gap_org_bar < 1e-6) {
            output.iter6 = iter;
            output.time6 = solve_elapsed_at_check;
            first_6 = false;
            std::cout << "Residual < 1e-6 at iter = " << iter << "\n" << std::flush;
        }
        if (normal_observation && first_8 && residuals.KKTx_and_gap_org_bar < 1e-8) {
            output.iter8 = iter;
            output.time8 = solve_elapsed_at_check;
            first_8 = false;
            std::cout << "Residual < 1e-8 at iter = " << iter << "\n" << std::flush;
        }

