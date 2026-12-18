#include "sieving_dispatch.cuh"
#include "../../state/model.cuh"
#include "../../kernels/cuda_check.h"
#include "../../../gpu/memory/compressible_memory.h"
#include "../../kernels/sieving_dispatch_kernels.cuh"

#include <cstdint>
#include <stdexcept>

struct HPRLP_sieving_dispatch_state {
    int m = 0, n = 0;
    cudaStream_t stream = nullptr;
    std::uint8_t *column_mask = nullptr, *row_mask = nullptr;
    unsigned int *counts = nullptr;
    unsigned int *host_counts = nullptr;
    long long pending_iteration = -1;
    HPRLP_sieving_dispatch_snapshot snapshot;
};

namespace {
void release(HPRLP_sieving_dispatch_state *state) {
    // Called after stream completion, including the partial-allocation path.
    if (state->column_mask) cudaFree(state->column_mask);
    if (state->row_mask) cudaFree(state->row_mask);
    if (state->counts) cudaFree(state->counts);
    if (state->host_counts) cudaFreeHost(state->host_counts);
    delete state;
}
void check_workspace(const HPRLP_sieving_dispatch_state *state,
                     const HPRLP_workspace_gpu *workspace) {
    if (!state || !workspace || state->m != workspace->m ||
        state->n != workspace->n || state->stream != workspace->stream)
        throw std::invalid_argument("sieving dispatch workspace changed");
}
} // namespace

HPRLP_sieving_dispatch_state *hprlp_create_sieving_dispatch(
    const HPRLP_workspace_gpu *workspace) {
    if (!workspace || workspace->m < 0 || workspace->n < 0)
        throw std::invalid_argument("invalid sieving dispatch workspace");
    auto *state = new HPRLP_sieving_dispatch_state;
    state->m = workspace->m; state->n = workspace->n;
    state->stream = workspace->stream;
    try {
        if (state->n) CUDA_CHECK(hprlp_device_malloc_capacity(
            reinterpret_cast<void **>(&state->column_mask), state->n));
        if (state->m) CUDA_CHECK(hprlp_device_malloc_capacity(
            reinterpret_cast<void **>(&state->row_mask), state->m));
        CUDA_CHECK(hprlp_device_malloc_capacity(reinterpret_cast<void **>(&state->counts),
                              4 * sizeof(unsigned int)));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&state->host_counts),
                                  4 * sizeof(unsigned int)));
    } catch (...) {
        release(state);
        throw;
    }
    return state;
}

void hprlp_destroy_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
                                  const HPRLP_workspace_gpu *) {
    if (!state) return;
    CUDA_CHECK(cudaStreamSynchronize(state->stream));
    release(state);
}

bool hprlp_queue_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
    const HPRLP_workspace_gpu *workspace, long long iteration) {
    check_workspace(state, workspace);
    if (iteration < 0 || (state->snapshot.observations &&
        iteration <= state->snapshot.iteration)) return false;
    if (state->pending_iteration >= 0 && iteration <= state->pending_iteration)
        return false;
    if (state->pending_iteration >= 0)
        throw std::logic_error("sieving dispatch observation already pending");
    if ((state->n && (!workspace->x_bar || !workspace->l || !workspace->u)) ||
        (state->m && !workspace->y_bar))
        throw std::invalid_argument("sieving dispatch requires normal projections");
    CUDA_CHECK(cudaMemsetAsync(state->counts, 0, 4 * sizeof(unsigned int),
                               state->stream));
    const bool first = state->snapshot.observations == 0;
    hprlp_count_sieving_column_candidates(state->column_mask, workspace->x_bar,
        workspace->l, workspace->u, state->counts, state->n, first, state->stream);
    CUDA_CHECK(cudaGetLastError());
    hprlp_count_sieving_row_candidates(state->row_mask, workspace->y_bar,
        state->counts, state->m, first, state->stream);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(state->host_counts, state->counts,
        4 * sizeof(unsigned int), cudaMemcpyDeviceToHost, state->stream));
    state->pending_iteration = iteration;
    return true;
}

bool hprlp_finalize_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
    const HPRLP_workspace_gpu *workspace, double residual, long long iteration) {
    check_workspace(state, workspace);
    if (state->pending_iteration < 0) return false;
    if (state->pending_iteration != iteration)
        throw std::invalid_argument("sieving dispatch observation iteration mismatch");
    const bool observed = hprlp_sieving_dispatch_policy_observe(state->snapshot,
        state->n, state->m, static_cast<int>(state->host_counts[0]),
        static_cast<int>(state->host_counts[2]),
        static_cast<int>(state->host_counts[1]),
        static_cast<int>(state->host_counts[3]), residual, iteration);
    state->pending_iteration = -1;
    return observed;
}

bool hprlp_observe_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
    const HPRLP_workspace_gpu *workspace, double residual, long long iteration) {
    if (!hprlp_queue_sieving_dispatch(state, workspace, iteration)) return false;
    CUDA_CHECK(cudaStreamSynchronize(workspace->stream));
    return hprlp_finalize_sieving_dispatch(state, workspace, residual, iteration);
}

HPRLP_sieving_dispatch_snapshot hprlp_get_sieving_dispatch_snapshot(
    const HPRLP_sieving_dispatch_state *state) {
    return state ? state->snapshot : HPRLP_sieving_dispatch_snapshot{};
}

HPRLP_sieving_direction hprlp_choose_sieving_direction(
    const HPRLP_sieving_dispatch_state *state, HPRLP_sieving_direction previous) {
    return state ? hprlp_sieving_dispatch_policy_choose(state->snapshot, previous)
                 : previous;
}

void hprlp_invalidate_sieving_dispatch(HPRLP_sieving_dispatch_state *state) {
    if (state) hprlp_sieving_dispatch_policy_invalidate(state->snapshot);
}

const char *hprlp_sieving_direction_name(HPRLP_sieving_direction direction) {
    return direction == HPRLP_sieving_direction::Rows ? "rows" : "columns";
}
