    for (int iter = 0; ; ++iter) {
#include "monitor/observe.inc.cu"
#include "monitor/stop.inc.cu"
#include "monitor/progress.inc.cu"
#include "../postsolve/collect.inc.cu"
        if (use_motion) {
            if (!general_motion && (iter >= ihpr_policy::face_pair_limit ||
                                    time_since(t_start_solve) >=
                                        std::min(ihpr_policy::face_time_limit,
                                                 ihpr_policy::face_time_fraction * param->time_limit)))
                return fail_without_solution(iter);
            if (normal_observation && !general_motion)
                diagonal.observe(residuals.err_Rp_org_bar, residuals.err_Rd_org_bar);
            int batch = diagonal.advance(workspace, iter, param->max_iter);
            last_materialized_iteration = iter + batch;
            previous_pair_normal = true;
            previous_pair_materialized = true;
            iter += batch - 1;
            continue;
        }
#include "restart/apply.inc.cu"
#include "sieving/admit.inc.cu"
#include "iteration/advance.inc.cu"
#include "sieving/account.inc.cu"
        if (restart_applied) {
            restart_info.last_gap = compute_weighted_norm(&workspace);
        }

        restart_info.inner += iterations_advanced;
        iter += iterations_advanced - 1;
    }
