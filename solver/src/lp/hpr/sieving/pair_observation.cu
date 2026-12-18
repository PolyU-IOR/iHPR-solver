#include "pair_observation.cuh"
#include "../iteration/main_iterate.h"
#include "../../kernels/cuda_check.h"

#include <memory>
#include <stdexcept>

struct HPRLP_pair_observation {
    HPRLP_FLOAT *previous_x = nullptr;
    HPRLP_FLOAT *previous_y = nullptr;
    HPRLP_FLOAT *saved_x = nullptr;
    HPRLP_FLOAT *saved_y = nullptr;
    HPRLP_FLOAT *saved_x_hat = nullptr;
    HPRLP_FLOAT *factors = nullptr;
    HPRLP_FLOAT *saved_factors = nullptr;
    ~HPRLP_pair_observation() {
        cudaFree(previous_x); cudaFree(previous_y);
        cudaFree(saved_x); cudaFree(saved_y); cudaFree(saved_x_hat);
        cudaFree(factors); cudaFree(saved_factors);
    }
};

namespace {
void allocate(HPRLP_FLOAT **pointer, int size) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(pointer),
        static_cast<std::size_t>(size > 0 ? size : 1) * sizeof(HPRLP_FLOAT)));
}
void copy(HPRLP_FLOAT *to, const HPRLP_FLOAT *from, int size,
          cudaStream_t stream) {
    if (size > 0) CUDA_CHECK(cudaMemcpyAsync(to, from,
        static_cast<std::size_t>(size) * sizeof(HPRLP_FLOAT),
        cudaMemcpyDeviceToDevice, stream));
}
__global__ void materialize_fixed_output(
    const std::uint8_t *mask, const HPRLP_FLOAT *anchor,
    const HPRLP_FLOAT *objective, const HPRLP_FLOAT *aty,
    HPRLP_FLOAT *x, HPRLP_FLOAT *bar, HPRLP_FLOAT *hat,
    HPRLP_FLOAT *z, HPRLP_FLOAT *movement, int n) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n || mask[j] == HPRLP_XBAR_INTERIOR) return;
    x[j] = bar[j] = hat[j] = anchor[j];
    z[j] = objective[j] - aty[j];
    movement[j] = 0;
}
}

void hprlp_initialize_pair_observation(HPRLP_workspace_gpu *ws) {
    if (ws->pair_observation) return;
    std::unique_ptr<HPRLP_pair_observation> state(new HPRLP_pair_observation);
    allocate(&state->previous_x, ws->n); allocate(&state->previous_y, ws->m);
    allocate(&state->saved_x, ws->n); allocate(&state->saved_y, ws->m);
    allocate(&state->saved_x_hat, ws->n);
    allocate(&state->factors, 2); allocate(&state->saved_factors, 2);
    ws->pair_observation = state.release();
}
void hprlp_free_pair_observation(HPRLP_workspace_gpu *ws) {
    if (!ws || !ws->pair_observation) return;
    CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    delete ws->pair_observation;
    ws->pair_observation = nullptr;
}
HPRLP_FLOAT *hprlp_pair_input_x(HPRLP_workspace_gpu *ws) {
    return ws->pair_observation ? ws->pair_observation->previous_x : nullptr;
}
HPRLP_FLOAT *hprlp_pair_input_y(HPRLP_workspace_gpu *ws) {
    return ws->pair_observation ? ws->pair_observation->previous_y : nullptr;
}
void hprlp_snapshot_pair_factors(HPRLP_workspace_gpu *ws) {
    if (ws->pair_observation)
        copy(ws->pair_observation->factors, ws->halpern_factors, 2, ws->stream);
}
void hprlp_snapshot_pair_input(HPRLP_workspace_gpu *ws) {
    if (!ws->pair_observation) return;
    copy(hprlp_pair_input_x(ws), ws->x, ws->n, ws->stream);
    copy(hprlp_pair_input_y(ws), ws->y, ws->m, ws->stream);
    hprlp_snapshot_pair_factors(ws);
}
void hprlp_materialize_pair_output(
    HPRLP_workspace_gpu *ws, const std::uint8_t *mask) {
    auto *state = ws->pair_observation;
    if (!state) throw std::runtime_error("missing last-pair observation storage");
    copy(state->saved_x, ws->x, ws->n, ws->stream);
    copy(state->saved_y, ws->y, ws->m, ws->stream);
    copy(state->saved_x_hat, ws->x_hat, ws->n, ws->stream);
    copy(state->saved_factors, ws->halpern_factors, 2, ws->stream);
    auto restore = [&]() {
        copy(ws->x, state->saved_x, ws->n, ws->stream);
        copy(ws->y, state->saved_y, ws->m, ws->stream);
        copy(ws->x_hat, state->saved_x_hat, ws->n, ws->stream);
        copy(ws->halpern_factors, state->saved_factors, 2, ws->stream);
    };
    try {
        copy(ws->x, state->previous_x, ws->n, ws->stream);
        copy(ws->y, state->previous_y, ws->m, ws->stream);
        copy(ws->halpern_factors, state->factors, 2, ws->stream);
        update_zx_check_gpu(ws);
        if (mask && ws->n > 0) {
            materialize_fixed_output<<<(ws->n + 255) / 256, 256, 0, ws->stream>>>(
                mask, ws->last_x, ws->c, ws->ATy, ws->x,
                ws->x_bar, ws->x_hat, ws->z_bar, ws->x_temp, ws->n);
            CUDA_CHECK(cudaGetLastError());
        }
        // Replay must not replace caches belonging to the accepted fast pair.
        update_y_check_cusparse_gpu(ws);
        restore();
    } catch (...) {
        restore();
        throw;
    }
}
