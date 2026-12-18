// Included by row_sieving.cu; not a separate build target.
// Note 11.2 metric selection uses the same numerical estimator as columns.
namespace {
void use_global_row_metric(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws,
                           const char *reason = "global_only") {
    if (ws->sieved_lambda_engaged) {
        const auto precision = std::cout.precision();
        std::cout << "[sieved lambda] epoch=" << ws->sieved_lambda_epoch
                  << " mode=rows engaged=false iteration_lambda="
                  << std::setprecision(17) << ws->lambda_max
                  << " reason=" << reason << '\n';
        std::cout.precision(precision);
    }
    ws->iteration_lambda = ws->lambda_max;
    ws->sieved_lambda_engaged = false;
    s->iteration_lambda = ws->lambda_max;
    s->metric_engaged = false;
}

void update_row_metric(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws,
    const HPRLP_parameters *p, const HPRLP_residuals *residuals,
    bool first, bool changed, int epoch_k) {
    const bool engaged = ws->sieved_lambda_engaged;
    if (changed) s->metric_valid = false;
    if (!s->active || !p->use_sieved_lambda || p->sieved_lambda_rho == 0.0 ||
        (!first && !engaged)) {
        use_global_row_metric(s, ws);
        return;
    }
    // Eligibility gates only k0. A rejected/global epoch can never lower its
    // metric later. Once engaged, every released row is included regardless
    // of a later residual increase or the original minimum-drop gate.
    if (first && (!residuals || !residuals->is_updated ||
        !hprlp_sieved_lambda_eligible(true, residuals->err_Rp_org_bar,
            residuals->err_Rd_org_bar, residuals->rel_gap_bar,
            p->sieved_lambda_activation_tol))) {
        use_global_row_metric(s, ws);
        return;
    }
    if (!first && !changed) return; // Exact metric reuse for unchanged R.

    const HPRLP_FLOAT cutoff = first && p->sieved_lambda_min_drop > 0.0
        ? (1.0 - p->sieved_lambda_min_drop) * ws->lambda_max
        : std::numeric_limits<HPRLP_FLOAT>::infinity();
    auto estimate = [&](bool retry) {
        const auto started = Clock::now();
        if (retry) {
            hprlp_free_sieved_lambda_workspace(s->lambda_workspace);
            s->lambda_workspace = nullptr;
            ++s->lambda_retries;
        }
        if (!s->lambda_workspace)
            s->lambda_workspace = hprlp_create_sieved_lambda_workspace(ws->stream,
                ws->cublasHandle,ws->spmv_A->cusparseHandle,
                p->print_debug_info);
        // B has retained rows and the original column space. Its borrowed
        // allocations remain live until the estimator completes this stream.
        s->lambda_estimate = hprlp_estimate_sieved_lambda(
            s->lambda_workspace, s->B, nullptr, 100, 1e-4, cutoff);
        s->estimate_revision = s->support_revision;
        ++s->lambda_estimates;
        s->lambda_iterations += s->lambda_estimate.iterations;
        const double seconds = elapsed(started);
        s->lambda_time += seconds;
        const auto status = s->lambda_estimate.status;
        const char *label = status == HPRLP_sieved_lambda_status::Converged
            ? "converged" : status == HPRLP_sieved_lambda_status::IterationLimit
            ? "iteration_limit" : status == HPRLP_sieved_lambda_status::Rejected
            ? "rejected" : "invalid";
        const auto flags = std::cout.flags();
        const auto precision = std::cout.precision();
        std::cout << "[sieved lambda] epoch=" << ws->sieved_lambda_epoch
                  << " k=" << epoch_k << " matrix_revision=" << s->support_revision
                  << " mode=rows retained=" << s->retained << " delta=0 status=" << label
                  << " lambda=" << std::setprecision(17) << s->lambda_estimate.value
                  << " lower_bound=" << s->lambda_estimate.rejection_lower_bound
                  << " rejection_cutoff=" << cutoff << " global_lambda=" << ws->lambda_max
                  << " power_iterations=" << s->lambda_estimate.iterations
                  << " seconds=" << seconds
                  << " reason=" << (retry ? "estimate_retry" : "matrix_estimate") << '\n';
        std::cout.flags(flags); std::cout.precision(precision);
    };
    const bool cached = s->estimate_revision == s->support_revision;
    const bool cached_rejection = first && cached &&
        s->lambda_estimate.status == HPRLP_sieved_lambda_status::Rejected &&
        hprlp_sieved_lambda_rejection_still_applies(
            s->lambda_estimate.rejection_lower_bound, ws->lambda_max,
            p->sieved_lambda_min_drop);
    if (!cached || (!cached_rejection &&
        s->lambda_estimate.status != HPRLP_sieved_lambda_status::Converged))
        estimate(false);
    auto blend = [&]() {
        return s->lambda_estimate.status == HPRLP_sieved_lambda_status::Converged
            ? hprlp_blend_sieved_lambda_estimate(s->lambda_estimate.value,
                ws->lambda_max, p->sieved_lambda_rho) : NAN;
    };
    HPRLP_FLOAT selected = blend();
    if (!std::isfinite(selected) && engaged) {
        estimate(true); // Same cold retry policy and 100-step call cap as columns.
        selected = blend();
    }
    s->metric_valid = s->lambda_estimate.status == HPRLP_sieved_lambda_status::Converged;
    if (!std::isfinite(selected) || (first &&
        !hprlp_sieved_lambda_meets_min_drop(s->lambda_estimate.value,
            ws->lambda_max, p->sieved_lambda_min_drop))) {
        use_global_row_metric(s, ws, std::isfinite(selected)
            ? "insufficient_drop" : "estimate_failed_global_fallback");
        return;
    }
    // Lazy initialization chooses lambda_-1=lambda_0 from B_0. Since every
    // nonzero-anchor row is retained, B_-1 is a row subset of B_0; the same
    // bound covers it. No update used the preceding global placeholder.
    // This saves a separate B_-1 build/estimate without lowering a committed
    // metric. Numerical power estimates +1.01 are NOT certified upper bounds.
    if (!first) selected = std::max(ws->iteration_lambda, selected);
    ws->iteration_lambda = selected;
    ws->sieved_lambda_engaged = true;
    s->iteration_lambda = selected;
    s->metric_engaged = true;
    if (!engaged) ++s->lambda_activations;
    const auto flags = std::cout.flags();
    const auto precision = std::cout.precision();
    std::cout << "[sieved lambda] epoch=" << ws->sieved_lambda_epoch
              << " k=" << epoch_k << " matrix_revision=" << s->support_revision
              << " mode=rows engaged=true lambda=" << std::setprecision(17)
              << s->lambda_estimate.value << " global_lambda=" << ws->lambda_max
              << " rho=" << p->sieved_lambda_rho << " min_drop=" << p->sieved_lambda_min_drop
              << " activation_tol=" << p->sieved_lambda_activation_tol
              << " iteration_lambda=" << selected
              << " reason=" << (first ? "activate" : "matrix_changed") << '\n';
    std::cout.flags(flags); std::cout.precision(precision);
}
} // namespace
