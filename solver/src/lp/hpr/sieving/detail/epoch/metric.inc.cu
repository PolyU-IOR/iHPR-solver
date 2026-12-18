// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Connect the current support to sieved_lambda and enforce epoch metric rules.

// ---- Numerical sieved metric lifecycle ----
void hprlp_restart_sieved_lambda_epoch(HPRLP_workspace_gpu *workspace, int iteration) {
    if (!workspace) return;
    if (workspace->sieved_lambda_engaged) {
        std::cout << "[sieved lambda] iteration=" << iteration
                  << " epoch=" << workspace->sieved_lambda_epoch
                  << " reason=restart_epoch_end" << std::endl;
    }
    ++workspace->sieved_lambda_epoch;
    workspace->sieved_lambda_engaged = false;
    workspace->iteration_lambda = workspace->lambda_max;
}

bool hprlp_update_sieved_lambda(
    HPRLP_workspace_gpu *workspace, const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals, int iteration) {
    if (!workspace || !parameters || !residuals) return false;
    const bool engaged = workspace->sieved_lambda_engaged;
    if (!engaged) workspace->iteration_lambda = workspace->lambda_max;
    const bool active = parameters->use_sieved_matrix &&
        parameters->use_sieved_lambda && hprlp_sieved_matrix_active(workspace);
    if (!active) {
        if (workspace->sieved_matrix) {
            workspace->sieved_matrix->sieved_lambda_rejected_lower_bound =
                std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
        }
        if (engaged) {
            std::cout << "[sieved lambda] iteration=" << iteration
                      << " epoch=" << workspace->sieved_lambda_epoch
                      << " engaged=false iteration_lambda=" << std::scientific
                      << std::setprecision(8) << workspace->lambda_max
                      << " reason=sieving_exit" << std::defaultfloat
                      << std::setprecision(2) << std::endl;
        }
        workspace->sieved_lambda_engaged = false;
        workspace->iteration_lambda = workspace->lambda_max;
        return true;
    }
    auto *state = workspace->sieved_matrix;
    const bool rows = state->mode == HPRLP_sieved_mode::Rows;
    if (rows) {
        state->sieved_lambda_rejected_lower_bound =
            std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    }
    // Residuals gate only the first activation. A released coordinate must be
    // included in a new estimate even when the residual has since increased.
    if (!engaged && (!residuals->is_updated ||
        !hprlp_sieved_lambda_eligible(true, residuals->err_Rp_org_bar,
            residuals->err_Rd_org_bar, residuals->rel_gap_bar,
            parameters->sieved_lambda_activation_tol))) return true;
    const sparseMatrix &base = rows ? state->row_A : state->AT;
    const int delta_count = rows ? state->row_delta_count : state->delta_count;
    const sparseMatrix *delta = delta_count > 0
        ? (rows ? &state->row_delta_A : &state->delta_AT) : nullptr;
    const long long retained = static_cast<long long>(base.row) + delta_count;
    if (retained >= (rows ? workspace->m : workspace->n)) return !engaged;

    auto blended_value = [&]() {
        return state->sieved_lambda_estimate.status == HPRLP_sieved_lambda_status::Converged
            ? hprlp_blend_sieved_lambda_estimate(state->sieved_lambda_estimate.value,
                workspace->lambda_max, parameters->sieved_lambda_rho)
            : std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    };
    const bool rejected_estimate_expired =
        state->sieved_lambda_estimate.status == HPRLP_sieved_lambda_status::Rejected &&
        (engaged || !hprlp_sieved_lambda_rejection_still_applies(
            state->sieved_lambda_estimate.rejection_lower_bound,
            workspace->lambda_max, parameters->sieved_lambda_min_drop));
    const bool changed = state->sieved_lambda_attempt_revision != state->sieved_lambda_revision ||
        rejected_estimate_expired;
    if (!engaged && !rows && hprlp_sieved_lambda_rejection_still_applies(
            state->sieved_lambda_rejected_lower_bound, workspace->lambda_max,
            parameters->sieved_lambda_min_drop)) {
        if (changed && state->sieved_lambda_last_rejection_skip_revision !=
                state->sieved_lambda_revision) {
            state->sieved_lambda_last_rejection_skip_revision = state->sieved_lambda_revision;
            std::cout << "[sieved lambda] iteration=" << iteration
                      << " epoch=" << workspace->sieved_lambda_epoch
                      << " matrix_revision=" << state->sieved_lambda_revision
                      << " mode=columns engaged=false lower_bound=" << std::scientific
                      << std::setprecision(8) << state->sieved_lambda_rejected_lower_bound
                      << " global_lambda=" << workspace->lambda_max
                      << " min_drop=" << parameters->sieved_lambda_min_drop
                      << " iteration_lambda=" << workspace->iteration_lambda
                      << " reason=cached_rejection" << std::defaultfloat
                      << std::setprecision(2) << std::endl;
        }
        // This is a rejection proof, not a spectrum estimate for this matrix.
        // Leave its attempt revision unchanged so a relaxed cutoff can retry.
        return true;
    }
    auto estimate = [&](bool retry) {
        const auto started = std::chrono::steady_clock::now();
        if (retry) {
            hprlp_free_sieved_lambda_workspace(state->sieved_lambda_workspace);
            state->sieved_lambda_workspace = nullptr;
            ++state->sieved_lambda_retries;
        }
        if (!state->sieved_lambda_workspace) {
            state->sieved_lambda_workspace = hprlp_create_sieved_lambda_workspace(workspace->stream,
                workspace->cublasHandle,workspace->spmv_A->cusparseHandle,
                parameters->print_debug_info);
        }
        state->sieved_lambda_attempt_revision = state->sieved_lambda_revision;
        const HPRLP_FLOAT rejection_cutoff = !engaged &&
            parameters->sieved_lambda_min_drop > 0.0 &&
            std::isfinite(workspace->lambda_max) && workspace->lambda_max > 0.0
            ? (1.0 - parameters->sieved_lambda_min_drop) * workspace->lambda_max
            : std::numeric_limits<HPRLP_FLOAT>::infinity();
        state->sieved_lambda_estimate = hprlp_estimate_sieved_lambda(
            state->sieved_lambda_workspace, base, delta, 100,
            1e-4, rejection_cutoff);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        ++state->sieved_lambda_estimates;
        state->sieved_lambda_iterations += state->sieved_lambda_estimate.iterations;
        state->sieved_lambda_time += elapsed;
        const auto &result = state->sieved_lambda_estimate;
        const char *status = result.status == HPRLP_sieved_lambda_status::Converged
            ? "converged" : result.status == HPRLP_sieved_lambda_status::IterationLimit
            ? "iteration_limit" : result.status == HPRLP_sieved_lambda_status::Rejected
            ? "rejected" : "invalid";
        std::cout << "[sieved lambda] iteration=" << iteration
                  << " epoch=" << workspace->sieved_lambda_epoch
                  << " matrix_revision=" << state->sieved_lambda_revision
                  << " mode=" << (rows ? "rows" : "columns")
                  << " retained=" << retained << " delta=" << delta_count
                  << " status=" << status << " lambda=" << std::scientific
                  << std::setprecision(8) << result.value
                  << " lower_bound=" << result.rejection_lower_bound
                  << " rejection_cutoff=" << rejection_cutoff
                  << " global_lambda=" << workspace->lambda_max
                  << " power_iterations=" << result.iterations
                  << " seconds=" << elapsed
                  << " reason=" << (retry ? "estimate_retry" : "matrix_estimate")
                  << std::defaultfloat << std::setprecision(2) << std::endl;
    };
    if (changed) estimate(false);
    if (!engaged && state->sieved_lambda_estimate.status == HPRLP_sieved_lambda_status::Rejected) {
        const HPRLP_FLOAT lower_bound = state->sieved_lambda_estimate.rejection_lower_bound;
        if (!rows) state->sieved_lambda_rejected_lower_bound = lower_bound;
        if (changed) {
            std::cout << "[sieved lambda] iteration=" << iteration
                      << " epoch=" << workspace->sieved_lambda_epoch
                      << " matrix_revision=" << state->sieved_lambda_revision
                      << " mode=" << (rows ? "rows" : "columns")
                      << " engaged=false lower_bound=" << std::scientific
                      << std::setprecision(8) << lower_bound
                      << " global_lambda=" << workspace->lambda_max
                      << " min_drop=" << parameters->sieved_lambda_min_drop
                      << " iteration_lambda=" << workspace->iteration_lambda
                      << " reason=early_rejection" << std::defaultfloat
                      << std::setprecision(2) << std::endl;
        }
        return true;
    }
    HPRLP_FLOAT blended = blended_value();
    if (!std::isfinite(blended) && engaged) {
        estimate(true);
        blended = blended_value();
    }
    if (!std::isfinite(blended)) {
        if (engaged) {
            std::cerr << "[sieved lambda] iteration=" << iteration
                      << " epoch=" << workspace->sieved_lambda_epoch
                      << " reason=estimate_failed" << std::endl;
        }
        return !engaged;
    }
    // The decrease threshold gates entry only. An engaged epoch still needs
    // the current matrix's estimate even if its spectral decrease is smaller.
    if (!engaged && !hprlp_sieved_lambda_meets_min_drop(
            state->sieved_lambda_estimate.value, workspace->lambda_max,
            parameters->sieved_lambda_min_drop)) {
        if (!rows) state->sieved_lambda_rejected_lower_bound = state->sieved_lambda_estimate.value;
        if (changed) {
            std::cout << "[sieved lambda] iteration=" << iteration
                      << " epoch=" << workspace->sieved_lambda_epoch
                      << " matrix_revision=" << state->sieved_lambda_revision
                      << " mode=" << (rows ? "rows" : "columns")
                      << " engaged=false lambda=" << std::scientific
                      << std::setprecision(8) << state->sieved_lambda_estimate.value
                      << " global_lambda=" << workspace->lambda_max
                      << " drop_ratio=" << 1.0 - state->sieved_lambda_estimate.value / workspace->lambda_max
                      << " min_drop=" << parameters->sieved_lambda_min_drop
                      << " iteration_lambda=" << workspace->iteration_lambda
                      << " reason=insufficient_drop" << std::defaultfloat
                      << std::setprecision(2) << std::endl;
        }
        return true;
    }
    if (state->sieving_epoch_started && engaged)
        blended = std::max(workspace->iteration_lambda, blended);
    const bool parameter_changed = workspace->iteration_lambda != blended;
    workspace->iteration_lambda = blended;
    workspace->sieved_lambda_engaged = true;
    if (!engaged) ++state->sieved_lambda_activations;
    if (!engaged || changed || parameter_changed) {
        std::cout << "[sieved lambda] iteration=" << iteration
                  << " epoch=" << workspace->sieved_lambda_epoch
                  << " matrix_revision=" << state->sieved_lambda_revision
                  << " mode=" << (rows ? "rows" : "columns")
                  << " engaged=true lambda=" << std::scientific
                  << std::setprecision(8) << state->sieved_lambda_estimate.value
                  << " global_lambda=" << workspace->lambda_max
                  << " rho=" << parameters->sieved_lambda_rho
                  << " min_drop=" << parameters->sieved_lambda_min_drop
                  << " activation_tol=" << parameters->sieved_lambda_activation_tol
                  << " iteration_lambda=" << blended
                  << " reason=" << (!engaged ? "activate" : changed ? "matrix_changed" : "global_reference_changed")
                  << std::defaultfloat << std::setprecision(2) << std::endl;
    }
    return true;
}

bool hprlp_update_epoch_sieved_lambda(
    HPRLP_workspace_gpu *workspace, const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals, int iteration, bool first) {
    if (!workspace || !parameters || !residuals) return false;
    const HPRLP_FLOAT previous = workspace->iteration_lambda;
    const bool engaged = workspace->sieved_lambda_engaged;
    // Starting with the global metric commits this epoch to it: a later
    // decrease would violate Algorithm 3.1. rho=0 never needs an estimate.
    if (!parameters->use_sieved_matrix || !parameters->use_sieved_lambda ||
        parameters->sieved_lambda_rho == 0.0 || (!first && !engaged)) {
        workspace->iteration_lambda = workspace->lambda_max;
        return true;
    }
    const bool valid = hprlp_update_sieved_lambda(
        workspace, parameters, residuals, iteration);
    if (!valid || !std::isfinite(workspace->iteration_lambda) ||
        workspace->iteration_lambda <= 0.0) {
        // An invalid sieved estimate falls back to the global metric.
        workspace->iteration_lambda = workspace->lambda_max;
    }
    if (engaged) {
        workspace->iteration_lambda = std::min(workspace->lambda_max,
            std::max(previous, workspace->iteration_lambda));
        workspace->sieved_lambda_engaged = true;
    }
    return std::isfinite(workspace->iteration_lambda) && workspace->iteration_lambda > 0.0;
}
