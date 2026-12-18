// Host-only control shared by native and distributed orchestration.
/**
 * Progress-aware phase and sigma-trial orchestration for one solve.
 */
static void update_phase2_control(
        HPRLP_control_state *control,
        const HPRLP_progress_metrics &progress,
        const HPRLP_residuals &residuals,
        int iter,
        const HPRLP_parameters *param) {
    if (!std::isfinite(control->phase2_primal_reference) &&
        std::isfinite(residuals.err_Rp_org_bar)) {
        control->phase2_primal_reference =
            std::max(std::abs(residuals.err_Rp_org_bar), 1e-12);
    }
    if (!param->enable_progress_control || !param->enable_phase2_control ||
        iter == 0) return;
    const HPRLP_phase_update update = hprlp_update_phase2_state(
        control->phase2_identified, control->phase2_confirmations,
        residuals.err_Rp_org_bar, control->phase2_primal_reference, progress);
    control->phase2_identified = update.identified;
    control->phase2_confirmations = update.confirmations;
    control->phase2_event = update.event;
    if (update.event != HPRLPPhaseEvent::None) {
        control->phase2_age_checks = 0;
        if (update.event == HPRLPPhaseEvent::Entered) {
            control->phase2_entry_primal = std::abs(residuals.err_Rp_org_bar);
        } else {
            control->phase2_entry_primal =
                std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
            if (hprlp_sigma_settled_block_should_clear(update.event))
                control->sigma_phase_settled_blocked = false;
        }
    } else if (control->phase2_identified) {
        ++control->phase2_age_checks;
    } else {
        control->phase2_age_checks = 0;
    }
    if ((param->debug_restart || param->debug_sigma) &&
        update.event != HPRLPPhaseEvent::None) {
        std::cout << "Phase 2 event at iteration " << iter
                  << ": reason=" << hprlp_phase_event_name(update.event)
                  << ", primal_residual=" << std::abs(residuals.err_Rp_org_bar)
                  << ", threshold=" << update.primal_threshold
                  << ", active_set_change_ratio="
                  << progress.active_set_change_ratio
                  << ", step_direction_cosine="
                  << progress.step_direction_cosine << std::endl;
    }
}

static void apply_periodic_control(
        HPRLP_control_state *control,
        const HPRLP_progress_metrics &progress,
        HPRLP_restart *restart,
        HPRLP_workspace_gpu *workspace,
        const HPRLP_residuals &residuals,
        int iter,
        const HPRLP_parameters *param,
        const std::string &status,
        bool use_best_sigma = true) {
    check_restart(restart, iter, param, workspace->sigma, progress);
    const bool revoked = control->phase2_event != HPRLPPhaseEvent::None &&
        control->phase2_event != HPRLPPhaseEvent::Entered;
    if (control->sigma_trial_active &&
        (revoked || iter - control->sigma_trial_iter >= 5 * param->check_iter)) {
        const HPRLP_FLOAT rp = std::abs(residuals.err_Rp_org_bar);
        const HPRLP_FLOAT rd = std::abs(residuals.err_Rd_org_bar);
        const HPRLP_FLOAT kkt = std::abs(residuals.KKTx_and_gap_org_bar);
        HPRLP_trial_assessment assessment = revoked
            ? HPRLP_trial_assessment{false, HPRLPTrialReason::Phase2Revoked}
            : hprlp_assess_sigma_trial(
                control->sigma_trial_rp_before, control->sigma_trial_rd_before,
                control->sigma_trial_kkt_before, rp, rd, kkt, param->stop_tol);
        control->sigma_trial_active = false;
        control->sigma_trial_last_resolution_iter = iter;
        const bool terminal_keep = !assessment.accepted &&
            control->sigma_trial_accepted_once && !revoked &&
            hprlp_sigma_trial_should_keep_terminal(
                control->sigma_trial_rp_before, control->sigma_trial_rd_before,
                control->sigma_trial_kkt_before, rp, rd, kkt);
        if (assessment.accepted) {
            control->sigma_trial_blocked = false;
            control->sigma_trial_accepted_once = true;
        } else if (terminal_keep) {
            control->sigma_trial_blocked = true;
            restart->best_sigma = workspace->sigma;
        } else {
            workspace->sigma = control->sigma_trial_sigma_before;
            restart->restart_flag = HPRLP_SIGMA_TRIAL_ROLLBACK_FLAG;
            restart->best_sigma = workspace->sigma;
            control->sigma_trial_blocked = true;
            control->sigma_trial_rollback_blocked = true;
        }
        if (param->debug_restart || param->debug_sigma)
            std::cout << "Sigma trial resolved at iteration " << iter
                      << ": reason=" << hprlp_trial_reason_name(assessment.reason)
                      << ", accepted=" << (assessment.accepted || terminal_keep)
                      << ", sigma=" << workspace->sigma << std::endl;
    }
    if (status == "CONTINUE" &&
        control->phase2_event == HPRLPPhaseEvent::ExitedPrimalRebound &&
        !control->sigma_trial_active &&
        restart->restart_flag != HPRLP_SIGMA_TRIAL_ROLLBACK_FLAG &&
        !(std::isfinite(param->fixed_sigma) && param->fixed_sigma > 0.0)) {
        if (use_best_sigma && std::isfinite(restart->best_sigma) && restart->best_sigma > 0.0)
            workspace->sigma = restart->best_sigma;
        restart->restart_flag = HPRLP_PHASE2_REBOUND_RESTART_FLAG;
    }
    if (hprlp_sigma_trial_floor_recovery_ready(
            *control, iter, param->check_iter, progress,
            residuals.err_Rp_org_bar, residuals.err_Rd_org_bar,
            param->stop_tol)) {
        control->sigma_trial_blocked = false;
        control->sigma_trial_rollback_blocked = false;
        control->sigma_trial_floor_recovery_used = true;
        control->sigma_trial_last_resolution_iter = iter;
    }
    if (!control->sigma_trial_active && !control->sigma_trial_blocked &&
        !control->sigma_phase_settled_blocked &&
        !control->sigma_trial_accepted_once && control->phase2_identified &&
        control->phase2_age_checks >= 5 &&
        std::isfinite(progress.active_set_change_ratio) &&
        progress.active_set_change_ratio <= 1e-3 &&
        std::isfinite(progress.step_direction_cosine) &&
        hprlp_sigma_path_should_block(progress, residuals.err_Rp_org_bar,
                                      residuals.err_Rd_org_bar))
        control->sigma_phase_settled_blocked = true;
    if (HPRLP_SIGMA_REBALANCE_ENABLED && status == "CONTINUE" &&
        !(std::isfinite(param->fixed_sigma) && param->fixed_sigma > 0.0) &&
        !control->sigma_trial_active && !control->sigma_trial_blocked &&
        !control->sigma_phase_settled_blocked &&
        iter - control->sigma_trial_last_resolution_iter >= 5 * param->check_iter &&
        check_sigma_rebalance_restart(
            restart, &residuals, iter, param, *control, progress,
            control->sigma_trial_accepted_once ? 4.4 : 4.0)) {
        control->sigma_trial_active = true;
        control->sigma_trial_iter = iter;
        control->sigma_trial_sigma_before = workspace->sigma;
        control->sigma_trial_rp_before = std::abs(residuals.err_Rp_org_bar);
        control->sigma_trial_rd_before = std::abs(residuals.err_Rd_org_bar);
        control->sigma_trial_kkt_before =
            std::abs(residuals.KKTx_and_gap_org_bar);
    }
    if (param->enable_progress_control && status == "CONTINUE" &&
        !control->sigma_trial_active &&
        !(std::isfinite(param->fixed_sigma) && param->fixed_sigma > 0.0)) {
        const int stall_window_iterations =
            HPRLP_ONE_SIDED_STALL_CHECKS * param->check_iter;
        if (control->one_sided_stall_trial_active &&
            iter - control->one_sided_stall_trial_iter >=
                stall_window_iterations) {
            const bool rollback =
                hprlp_one_sided_stall_trial_should_rollback(
                    control->one_sided_stall_trial_side,
                    control->one_sided_stall_trial_target_before,
                    residuals.err_Rp_org_bar, residuals.err_Rd_org_bar,
                    param->stop_tol);
            control->one_sided_stall_trial_active = false;
            if (rollback) {
                workspace->sigma =
                    control->one_sided_stall_trial_sigma_before;
                restart->restart_flag = HPRLP_SIGMA_TRIAL_ROLLBACK_FLAG;
                restart->best_sigma = workspace->sigma;
                control->one_sided_stall_blocked = true;
                control->one_sided_stall_active = false;
                if (param->debug_restart || param->debug_sigma)
                    std::cout << std::scientific << std::setprecision(16)
                              << "One-sided feasibility stall trial rolled back at iteration "
                              << iter
                              << ": target_before="
                              << control->one_sided_stall_trial_target_before
                              << ", residual_primal="
                              << residuals.err_Rp_org_bar
                              << ", residual_dual="
                              << residuals.err_Rd_org_bar
                              << ", restored_sigma=" << workspace->sigma
                              << std::defaultfloat << std::setprecision(2)
                              << std::endl;
            }
        }
        const HPRLP_one_sided_stall_update stall =
            hprlp_update_one_sided_stall(
                control->one_sided_stall_active,
                control->one_sided_stall_side,
                control->one_sided_stall_best_iter,
                control->one_sided_stall_best_target, iter,
                residuals.err_Rp_org_bar, residuals.err_Rd_org_bar,
                param->stop_tol,
                stall_window_iterations);
        control->one_sided_stall_active = stall.active;
        control->one_sided_stall_side = stall.side;
        control->one_sided_stall_best_iter = stall.best_iter;
        control->one_sided_stall_best_target = stall.best_target;
        if (stall.trigger && !control->one_sided_stall_blocked) {
            const bool changes_direction =
                control->one_sided_stall_last_correction_side != 0 &&
                stall.side != control->one_sided_stall_last_correction_side;
            if (changes_direction &&
                control->one_sided_stall_direction_transitions >= 1) {
                control->one_sided_stall_blocked = true;
                if (param->debug_restart || param->debug_sigma)
                    std::cout
                        << "One-sided feasibility stall correction blocked at iteration "
                        << iter
                        << ": reason=repeated_direction_transition"
                        << ", side=" << stall.side << std::endl;
            }
        }
        if (stall.trigger && !control->one_sided_stall_blocked) {
            const HPRLP_FLOAT old_sigma = workspace->sigma;
            const HPRLP_sigma_update_result correction =
                hprlp_one_sided_stall_sigma_update(
                    old_sigma, residuals.err_Rp_org_bar,
                    residuals.err_Rd_org_bar);
            if (correction.valid) {
                const bool changes_direction =
                    control->one_sided_stall_last_correction_side != 0 &&
                    stall.side != control->one_sided_stall_last_correction_side;
                if (changes_direction)
                    ++control->one_sided_stall_direction_transitions;
                control->one_sided_stall_last_correction_side = stall.side;
                control->one_sided_stall_trial_active = true;
                control->one_sided_stall_trial_iter = iter;
                control->one_sided_stall_trial_side = stall.side;
                control->one_sided_stall_trial_sigma_before = old_sigma;
                control->one_sided_stall_trial_target_before = std::max(
                    std::abs(residuals.err_Rp_org_bar),
                    std::abs(residuals.err_Rd_org_bar));
                workspace->sigma = correction.sigma;
                restart->restart_flag =
                    HPRLP_ONE_SIDED_STALL_RESTART_FLAG;
                restart->best_sigma = workspace->sigma;
                control->sigma_trial_last_resolution_iter = iter;
                if (param->debug_restart || param->debug_sigma)
                    std::cout << std::scientific << std::setprecision(16)
                              << "One-sided feasibility stall correction at iteration "
                              << iter
                              << ": old_sigma=" << old_sigma
                              << ", residual_primal="
                              << residuals.err_Rp_org_bar
                              << ", residual_dual="
                              << residuals.err_Rd_org_bar
                              << ", side=" << stall.side
                              << ", direction_transitions="
                              << control->one_sided_stall_direction_transitions
                              << ", new_sigma=" << workspace->sigma
                              << std::defaultfloat << std::setprecision(2)
                              << std::endl;
            }
        }
    }
    if (restart->restart_flag > 0 && !control->phase2_identified)
        control->phase2_confirmations = 0;
}
