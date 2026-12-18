        if (status != "CONTINUE") {
            if (!previous_pair_materialized)
                std::cout << "Output normal iteration: " << last_materialized_iteration
                          << " (completed updates: " << iter << ")\n";
            print_experiment_timing(iter);
            strncpy(output.status, status.c_str(), sizeof(output.status) - 1);
            output.status[sizeof(output.status) - 1] = '\0';  // Ensure null termination
            output.iter = iter;
            record_hpr(iter);
            output.gap = residuals.rel_gap_bar;
            output.residuals = residuals.KKTx_and_gap_org_bar;
            output.primal_obj = residuals.primal_obj_bar;
            cudaDeviceSynchronize();
            output.timing.solve_time = solve_elapsed_at_check;
            output.time = output.timing.solve_time;

            output.time4 = (output.time4 == 0.0) ? output.time : output.time4;
            output.time6 = (output.time6 == 0.0) ? output.time : output.time6;
            output.time8 = (output.time8 == 0.0) ? output.time : output.time8;
            output.iter4 = (output.iter4 == 0) ? output.iter : output.iter4;
            output.iter6 = (output.iter6 == 0) ? output.iter : output.iter6;
            output.iter8 = (output.iter8 == 0) ? output.iter : output.iter8;

            // GPU presolve and folding are inside the interval from the
            // original upload; CPU PSLP time is added explicitly.
            output.timing.total_time = reported_total_time();

            if (param->use_sieved_matrix) {
                hprlp_collect_sieved_matrix_results(&workspace, &output);
                hprlp_accumulate_row_sieving_results(row_sieving, &workspace, &output);
                if (first_row_sieved_iteration >= 0 &&
                    (output.sieved_first_iteration < 0 ||
                     first_row_sieved_iteration < output.sieved_first_iteration))
                    output.sieved_first_iteration = first_row_sieved_iteration;
                hprlp_print_row_sieving(row_sieving);
            }

            // Reuse a checked original point. A one-use presolver must
            // finish recovery after iteration storage has been released.
            HPRLP_solution_summary summary;
            summary.valid = true;
            summary.primal_objective = residuals.primal_obj_bar;
            summary.dual_objective = residuals.dual_obj_bar;
            summary.primal_residual = residuals.err_Rp_org_bar;
            summary.dual_residual = residuals.err_Rd_org_bar;
            summary.objective_gap = residuals.rel_gap_bar;
            if (checkpoint.original_ready) summary = checkpoint.summary;
            if (gpu_run) gpu_run->summary = checkpoint.summary;
            // The final projected pair is in the main workspace. Retire
            // iteration observers and sieved operators before allocating the
            // unscaled output vectors.
            if (progress_monitor_enabled) {
                hprlp_free_progress_monitor(&progress_monitor);
            }
            if (param->use_sieved_matrix) {
                hprlp_destroy_row_sieving(row_sieving, &workspace);
                row_sieving = nullptr;
                hprlp_destroy_sieving_dispatch(sieving_dispatch, &workspace);
                sieving_dispatch = nullptr;
                hprlp_free_sieved_matrix_state(&workspace);
            }
            hprlp_free_pair_observation(&workspace);

            auto collection_cleanup = hprlp::make_scope_exit([&] {
                release_host_point(output);
                free_workspace_on_error(&workspace);
                free_scaling_info(&scaling_info);
                free_lp_info_on_error(&lp_info_gpu);
            });
            // Destroy iteration descriptors before releasing the matrix and
            // bounds they reference. Collection only needs the final
            // projections and scaling factors.
            free_iteration_workspace(&workspace);
            free_lp_info(&lp_info_gpu);

            if (checkpoint.original_ready) checkpoint.transfer(output);
            else collect_final_solution(&workspace, &scaling_info, &output);
            if (status != "CANDIDATE") print_original_summary(output, summary);

            // Synchronize the unscaling and downloads before final cleanup.
            CUDA_CHECK(cudaDeviceSynchronize());
            free_workspace(&workspace);
            free_scaling_info(&scaling_info);
            collection_cleanup.release();
            cudaDeviceSynchronize();
            return output;
        }

