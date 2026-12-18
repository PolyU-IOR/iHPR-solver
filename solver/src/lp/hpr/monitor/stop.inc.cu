        // Only a newly observed NORMAL pair can authorize convergence.
        // Initial/sieved output is still useful for diagnostics at a hard limit.
        const bool normal_observation = iter > 0 && previous_pair_normal &&
            residuals.is_updated;
        const auto finite_observation = [&residuals] {
            return std::isfinite(residuals.primal_obj_bar) &&
                   std::isfinite(residuals.dual_obj_bar) &&
                   std::isfinite(residuals.err_Rp_org_bar) &&
                   std::isfinite(residuals.err_Rd_org_bar) &&
                   std::isfinite(residuals.rel_gap_bar) &&
                   std::isfinite(residuals.KKTx_and_gap_org_bar);
        };
        const bool pair_finite = finite_observation();
        if (residuals.is_updated && !pair_finite) {
            std::cerr << "[error] Nonfinite observation at completed iteration "
                      << iter << '\n';
            return fail_without_solution(iter);
        }
        // The working norms only schedule a recovery. They cannot certify
        // a projected pair, and an objective shift cannot trigger success.
        bool inspect_pair = normal_observation && pair_finite &&
                            residuals.err_Rp_org_bar <= param->stop_tol &&
                            residuals.err_Rd_org_bar <= param->stop_tol;
        if (inspect_pair && gpu_run && !time_limit_due && time_since(t_start_solve) < param->time_limit) {
            double tol = param->stop_tol;
            if (hprlp_active_face() && use_motion) {
                // Reach the original warm-start quality first, then improve
                // stationarity without moving the primal variables.
                inspect_pair = iter<ihpr_policy::face_pair_limit && iter>=next_projection &&
                    residuals.rel_gap_bar < .5 * tol &&
                    residuals.err_Rp_org_bar < .1*tol && residuals.err_Rd_org_bar < .03*tol;
                if (inspect_pair) {
                    const double scale = scaling_info.norm_c_org / gpu_run->screen.limits.c2;
                    auto inspect = [&](int k) {
                        compute_residuals(&workspace, &lp_info_gpu, &scaling_info, &residuals,
                                          iter, &restart_info, false, workspace.x);
                        double rd = residuals.err_Rd_org_bar * scale;
                        double error = residuals.KKTx_and_gap_org_bar;
                        if (k==1 || k%ihpr_policy::projection_stage==0 || (error<tol && rd<tol)) {
                            auto flags = std::cout.flags();
                            auto precision=std::cout.precision();
                            std::cout << "Recovery: price projection " << k << " "
                                      << std::scientific << std::setprecision(5) << rd << " "
                                      << residuals.rel_gap_bar << " " << error << " "
                                      << residuals.primal_obj_bar-residuals.dual_obj_bar << "\n";
                            std::cout.flags(flags);
                            std::cout.precision(precision);
                        }
                        if (!std::isfinite(rd) || !std::isfinite(error) ||
                            time_since(t_start_solve) >= std::min(ihpr_policy::face_time_limit,
                                ihpr_policy::face_time_fraction * param->time_limit)) return -1;
                        return int(error < tol && rd < .8 * tol && residuals.rel_gap_bar < .49 * tol);
                    };
                    auto prior=residuals;
                    auto began=time_now();
                    int from=iter;
                    inspect_pair=ihpr_projection::refine(workspace,diagonal,iter,
                            ihpr_policy::projection_limit(iter,param->max_iter),inspect);
                    projections+=iter-from;
                    projection_time+=time_since(began);
                    if(!inspect_pair){
                        residuals=prior;
                        diagonal.next=iter;
                        next_projection=iter+std::max(1500,(iter/600)*150);
                    }
                    last_residual_iteration = last_materialized_iteration = iter;
                }
            } else inspect_pair = gpu_run->screen.ready(workspace,scaling_info,residuals,tol,iter,use_motion);
        }
        const bool at_limit = iter >= param->max_iter;
        const bool expired = time_limit_due || (normal_observation && time_since(t_start_solve) >= param->time_limit);
        std::string status = at_limit ? "ITER_LIMIT" : expired ? "TIME_LIMIT" : "CONTINUE";
        if (!expired && (inspect_pair || (at_limit && normal_observation && !hprlp_active_face()))) {
            const auto begin = time_now();
            auto clock = ihpr_time::active;
            const auto prior = clock ? clock->point : ihpr_time::Clock::time_point{};
            auto trial = gpu_run ? gpu_run->trial : nullptr;
            const bool checked = checkpoint.evaluate(workspace, scaling_info, at_limit);
            checkpoint_time += time_since(begin);
            if (checked && trial) trial->extra = 0.; // already inside reported_total_time
            if (time_since(t_start_solve) >= param->time_limit)
                status = "TIME_LIMIT";
            else if (!checked)
                status = inspect_pair ? "CANDIDATE" : "ITER_LIMIT";
            else if (checkpoint.summary.lifted.passes(param->stop_tol))
                status = "OPTIMAL";
            else if (!at_limit && checkpoint.fallback(checkpoint.summary))
                status = "CANDIDATE"; // use the existing face or price fallback
            // Only continuation discards recovery and restores the previous clock.
            if (status == "CONTINUE") {
                checkpoint.discard();
                if (clock) clock->point = prior;
            }
        }

        if (status != "CONTINUE" &&
            last_residual_iteration != last_materialized_iteration) {
            // k0 may have materialized newer bars without a scheduled residual
            // fetch. At a hard limit report that saved normal output faithfully;
            // this does not execute another pair or authorize new convergence.
            compute_residuals(&workspace, &lp_info_gpu, &scaling_info, &residuals,
                last_materialized_iteration, &restart_info, false);
            last_residual_iteration = last_materialized_iteration;
            if (!finite_observation()) return fail_without_solution(iter);
        }

