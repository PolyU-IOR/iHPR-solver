#include "sieving_dispatch_kernels.cuh"

#include <algorithm>

namespace {
constexpr int threads = 256;
constexpr int warps = threads / 32;

__device__ void add_block_counts(unsigned int count, unsigned int changed,
                                unsigned int *destination) {
    __shared__ unsigned int counts[warps], changes[warps];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    for (int offset = 16; offset; offset >>= 1) {
        count += __shfl_down_sync(0xffffffffu, count, offset);
        changed += __shfl_down_sync(0xffffffffu, changed, offset);
    }
    if (lane == 0) { counts[warp] = count; changes[warp] = changed; }
    __syncthreads();
    if (warp == 0) {
        count = lane < warps ? counts[lane] : 0;
        changed = lane < warps ? changes[lane] : 0;
        for (int offset = 16; offset; offset >>= 1) {
            count += __shfl_down_sync(0xffffffffu, count, offset);
            changed += __shfl_down_sync(0xffffffffu, changed, offset);
        }
        if (lane == 0) {
            atomicAdd(destination, count);
            atomicAdd(destination + 1, changed);
        }
    }
}

__global__ void column_candidates(std::uint8_t *previous,
    const double *projected, const double *lower, const double *upper,
    unsigned int *counts, int n, bool first) {
    unsigned int free = 0, changed = 0;
    const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long j = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < n; j += stride) {
        const double value = projected[j];
        const std::uint8_t candidate = !(
            (isfinite(lower[j]) && value == lower[j]) ||
            (isfinite(upper[j]) && value == upper[j]));
        free += candidate;
        changed += first || previous[j] != candidate;
        previous[j] = candidate;
    }
    add_block_counts(free, changed, counts);
}

__global__ void row_candidates(std::uint8_t *previous,
    const double *projected, unsigned int *counts, int m, bool first) {
    unsigned int retained = 0, changed = 0;
    const long long stride = static_cast<long long>(blockDim.x) * gridDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < m; i += stride) {
        const std::uint8_t candidate = projected[i] != 0.0;
        retained += candidate;
        changed += first || previous[i] != candidate;
        previous[i] = candidate;
    }
    add_block_counts(retained, changed, counts + 2);
}

int blocks(int size) {
    return static_cast<int>(std::min<long long>((size + 255LL) / threads, 4096));
}
} // namespace

void hprlp_count_sieving_column_candidates(std::uint8_t *previous,
    const double *projected, const double *lower, const double *upper,
    unsigned int *counts, int n, bool first, cudaStream_t stream) {
    if (n > 0) column_candidates<<<blocks(n), threads, 0, stream>>>(
        previous, projected, lower, upper, counts, n, first);
}

void hprlp_count_sieving_row_candidates(std::uint8_t *previous,
    const double *projected, unsigned int *counts, int m, bool first,
    cudaStream_t stream) {
    if (m > 0) row_candidates<<<blocks(m), threads, 0, stream>>>(
        previous, projected, counts, m, first);
}
