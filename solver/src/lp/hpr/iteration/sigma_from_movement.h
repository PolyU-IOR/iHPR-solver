#pragma once
#include "../restart/restart_control.h"
#include <cmath>
#include <iomanip>
#include <iostream>
// Scalar sigma policy shared after native or distributed movement norms.
// Host-only arithmetic and safeguards; no device dependencies.
inline void hprlp_update_sigma_from_movement(
    HPRLP_restart *r, HPRLP_workspace_gpu *ws,
    HPRLP_residuals *residuals, const HPRLP_parameters *p,
    HPRLP_FLOAT primal_move, HPRLP_FLOAT dual_move,
    bool use_best_sigma = true) {
    const HPRLP_FLOAT old_sigma = ws->sigma;
    HPRLP_FLOAT candidate = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    HPRLP_FLOAT blend = 0.0;
    const HPRLP_FLOAT best_sigma =
        std::isfinite(r->best_sigma) && r->best_sigma > 0.0
        ? r->best_sigma : old_sigma;
    // Below this floor the movement ratio is numerically meaningless. The
    // existing safeguarded update preserves old_sigma for a NaN candidate.
    constexpr HPRLP_FLOAT movement_floor = 1e-14;
    if (primal_move >= movement_floor && dual_move >= movement_floor &&
        primal_move < 1e12 && dual_move < 1e12 &&
        std::isfinite(ws->lambda_max) && ws->lambda_max > 0.0 &&
        (!use_best_sigma || (std::isfinite(best_sigma) && best_sigma > 0.0))) {
        const HPRLP_FLOAT ratio =
            (primal_move / dual_move) / std::sqrt(ws->lambda_max);
        candidate = ratio;
        blend = 1.0;
        if (use_best_sigma) {
            const HPRLP_FLOAT gap_ratio =
                std::isfinite(r->current_gap) && std::isfinite(r->best_gap) &&
                r->best_gap > 0.0
                ? std::max(r->current_gap / r->best_gap, 0.0) : 1.0;
            blend = std::exp(-0.05 * gap_ratio);
            candidate = std::exp(blend * std::log(ratio) +
                                 (1.0 - blend) * std::log(best_sigma));
        }
    }
    const HPRLP_sigma_update_result result = hprlp_safeguarded_sigma_update(
        old_sigma, candidate, blend, p->enable_progress_control,
        residuals->err_Rp_org_bar, residuals->err_Rd_org_bar, p->stop_tol);
    ws->sigma = result.sigma;
    if (!(std::isfinite(ws->sigma) && ws->sigma > 0.0)) ws->sigma = 1.0;
    if (p->debug_sigma) {
        std::cout << std::scientific << std::setprecision(16)
                          << "Sigma update: restart_flag=" << r->restart_flag
                  << ", old_sigma=" << old_sigma
                  << ", primal_move=" << primal_move
                  << ", dual_move=" << dual_move
                  << ", best_sigma=" << best_sigma
                  << ", use_best_sigma=" << use_best_sigma
                  << ", sigma_candidate=" << candidate
                  << ", residual_primal=" << residuals->err_Rp_org_bar
                  << ", residual_dual=" << residuals->err_Rd_org_bar
                  << ", relative_gap=" << residuals->rel_gap_bar
                  << ", reason=" << result.reason
                  << ", new_sigma=" << ws->sigma
                          << std::defaultfloat << std::setprecision(2)
                          << std::endl;
    }
}
