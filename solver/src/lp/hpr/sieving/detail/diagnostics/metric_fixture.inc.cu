// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Independent test-fixture metric recording; not production metric selection.

void hprlp_record_sieving_metric(
    HPRLP_workspace_gpu *workspace, HPRLP_FLOAT bound, HPRLP_FLOAT chosen,
    bool first_selection, double seconds) {
    if (workspace == nullptr || workspace->sieved_matrix == nullptr) return;
    HPRLP_sieved_matrix_state *state = workspace->sieved_matrix;
    if (!state->sieving_epoch_started) return;
    if (!std::isfinite(bound) || bound < 0.0 ||
        !std::isfinite(chosen) || chosen <= 0.0 || chosen < bound ||
        chosen > workspace->lambda_max || !std::isfinite(seconds) ||
        seconds < 0.0) {
        throw std::invalid_argument("invalid sieving metric diagnostic");
    }
    state->sieving_metric_bound = bound;
    state->sieving_metric_bound_valid = true;
    ++state->sieved_lambda_estimates;
    state->sieved_lambda_time += seconds;
    if (first_selection) ++state->sieved_lambda_activations;
}
