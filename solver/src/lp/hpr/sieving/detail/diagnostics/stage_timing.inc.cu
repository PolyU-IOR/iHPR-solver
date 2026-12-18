// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Optional stage timing; never part of the default numerical path.

bool sieved_profile_enabled();

struct HPRLP_sieved_profile_token {
    bool enabled = false;
    std::chrono::steady_clock::time_point started{};
};

HPRLP_sieved_profile_token begin_sieved_stage_profile(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_sieved_matrix_state *state) {
    HPRLP_sieved_profile_token token;
    token.enabled = workspace != nullptr && state != nullptr &&
        state->profile_enabled;
    if (token.enabled) {
        CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
        token.started = std::chrono::steady_clock::now();
    }
    return token;
}

void finish_sieved_stage_profile(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_sieved_profile_token &token,
    HPRLP_sieved_stage_profile *profile) {
    if (!token.enabled || workspace == nullptr || profile == nullptr) return;
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    profile->calls += 1;
    profile->seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - token.started).count();
}
