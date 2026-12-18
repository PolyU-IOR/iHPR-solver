        // First physical admission is consumed after k0's full X, independently
        // of whether this epoch qualifies for a sieved metric.
        const bool row_epoch = param->use_sieved_matrix &&
            sieving_direction == HPRLP_sieving_direction::Rows;
        if (param->use_sieved_matrix && !row_epoch && !epoch_metric_pending) {
            if (residuals.is_updated) {
                const auto stage_started = experiment_stage_start();
                hprlp_update_sieved_matrix_mode(
                    &workspace, &lp_info_gpu, &scaling_info,
                    param, &residuals, iter,
                    true, workspace.check);
                experiment_stage_finish(
                    loop_timing.mode_maintenance, stage_started);
            } else {
                hprlp_update_sieved_matrix_mode(
                    &workspace, &lp_info_gpu, &scaling_info,
                    param, &residuals, iter,
                    false, workspace.check);
            }
        }
        const bool sieved_active = param->use_sieved_matrix &&
            (row_epoch ? hprlp_row_sieving_active(row_sieving)
                       : hprlp_sieved_matrix_active(&workspace));

        if (!representable_iteration_metric()) {
            std::cerr << "[error] Epoch sigma/lambda cannot be represented by the update kernels\n";
            return fail_without_solution(iter);
        }
        upload_halpern_iter_params_if_needed(&workspace);
        upload_halpern_restart_params(&workspace, &restart_info);

