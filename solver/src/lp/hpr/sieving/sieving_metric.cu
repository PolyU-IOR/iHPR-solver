#include "sieving_metric.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <new>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

enum MetricError : int {
    kInvalidMask = 1,
    kInvalidCsr = 2,
    kNonfiniteCoefficient = 4,
    kUnrepresentableBound = 8
};

struct MetricScratch {
    double row_max;
    double column_max;
    double bound;
    int error;
};

__global__ void validate_metric_mask(
    const std::uint8_t *mask, int columns, MetricScratch *scratch) {
    for (std::int64_t j = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < columns; j += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        if (mask[j] != HPRLP_XBAR_AT_LOWER && mask[j] != HPRLP_XBAR_AT_UPPER &&
            mask[j] != HPRLP_XBAR_INTERIOR) {
            atomicOr(&scratch->error, kInvalidMask);
        }
    }
}

// The same fixed summation tree is used for every mask. Replacing a zero by a
// nonnegative absolute coefficient cannot decrease a directed-rounded sum.
// A warp owns one row, so long sparse rows do not serialize on one GPU thread.
template <typename Offset, typename Index, bool Transposed>
__global__ void metric_absolute_row_max(
    int rows, int columns, std::int64_t nonzeros, const Offset *offsets,
    const Index *indices, const double *values, const std::uint8_t *mask,
    MetricScratch *scratch) {
    const int lane = threadIdx.x & 31;
    const std::int64_t warp =
        static_cast<std::int64_t>(blockIdx.x) * kWarps + threadIdx.x / 32;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * kWarps;
    for (std::int64_t row = warp; row < rows; row += stride) {
        const std::int64_t begin = offsets[row];
        const std::int64_t end = offsets[row + 1];
        if (begin < 0 || end < begin || end > nonzeros ||
            (row == 0 && begin != 0) || (row == rows - 1 && end != nonzeros)) {
            if (lane == 0) atomicOr(&scratch->error, kInvalidCsr);
            continue;
        }
        const bool retain_row = !Transposed || !mask ||
            mask[row] == HPRLP_XBAR_INTERIOR;
        double sum = 0.0;
        for (std::int64_t p = begin + lane; p < end; p += 32) {
            const std::int64_t column = indices[p];
            if (column < 0 || column >= columns) {
                atomicOr(&scratch->error, kInvalidCsr);
                continue;
            }
            const double value = values[p];
            if (!isfinite(value)) {
                atomicOr(&scratch->error, kNonfiniteCoefficient);
                continue;
            }
            if (retain_row && (Transposed || !mask ||
                               mask[column] == HPRLP_XBAR_INTERIOR)) {
                sum = __dadd_ru(sum, fabs(value));
            }
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            const double other = __shfl_down_sync(0xffffffffu, sum, offset);
            if (lane < offset) sum = __dadd_ru(sum, other);
        }
        if (lane == 0) {
            if (!isfinite(sum)) {
                atomicOr(&scratch->error, kUnrepresentableBound);
            } else {
                // Nonnegative IEEE binary64 bit patterns have integer order.
                double *maximum = Transposed ? &scratch->column_max : &scratch->row_max;
                atomicMax(reinterpret_cast<unsigned long long *>(maximum),
                          static_cast<unsigned long long>(__double_as_longlong(sum)));
            }
        }
    }
}

__global__ void finish_metric_bound(MetricScratch *scratch, bool full) {
    if (scratch->error != 0) {
        scratch->bound = nan("");
        return;
    }
    // ||B||_2^2 <= ||B||_1 ||B||_infinity. Upward multiplication also
    // preserves a positive subnormal certificate when the product underflows.
    double bound = __dmul_ru(scratch->row_max, scratch->column_max);
    if (!isfinite(bound)) {
        scratch->error = kUnrepresentableBound;
        scratch->bound = nan("");
        return;
    }
    if (full && bound == 0.0) bound = 1.0;
    scratch->bound = bound;
}

bool valid_matrix(const sparseMatrix *matrix, int rows, int columns) {
    if (!matrix || rows < 0 || columns < 0 || matrix->row != rows ||
        matrix->col != columns || matrix->numElements < 0) return false;
    if (static_cast<std::uint64_t>(matrix->numElements) >
        std::numeric_limits<std::size_t>::max() / sizeof(double)) return false;
    if (matrix->numElements == 0) return true;
    if (rows == 0 || columns == 0 || !matrix->value ||
        !hprlp_sparse_row_offsets(matrix) || !hprlp_sparse_column_indices(matrix)) return false;
    if ((matrix->rowPtr && matrix->rowPtr64) ||
        (matrix->colIndex && matrix->colIndex64)) return false;
    return matrix->rowPtr64 || matrix->numElements <= std::numeric_limits<int>::max();
}

bool same_storage(const sparseMatrix &left, const sparseMatrix &right) {
    return left.row == right.row && left.col == right.col &&
        left.numElements == right.numElements && left.rowPtr == right.rowPtr &&
        left.rowPtr64 == right.rowPtr64 && left.colIndex == right.colIndex &&
        left.colIndex64 == right.colIndex64 && left.value == right.value;
}

template <bool Transposed>
cudaError_t launch_metric_rows(
    const sparseMatrix &matrix, const std::uint8_t *mask,
    MetricScratch *scratch, cudaStream_t stream) {
    if (matrix.numElements == 0) return cudaSuccess;
    const int blocks = static_cast<int>(std::min<std::int64_t>(
        (static_cast<std::int64_t>(matrix.row) + kWarps - 1) / kWarps, 4096));
    if (matrix.rowPtr64) {
        if (matrix.colIndex64) {
            metric_absolute_row_max<std::int64_t, std::int64_t, Transposed>
                <<<blocks, kThreads, 0, stream>>>(matrix.row, matrix.col, matrix.numElements,
                    matrix.rowPtr64, matrix.colIndex64, matrix.value, mask, scratch);
        } else {
            metric_absolute_row_max<std::int64_t, int, Transposed>
                <<<blocks, kThreads, 0, stream>>>(matrix.row, matrix.col, matrix.numElements,
                    matrix.rowPtr64, matrix.colIndex, matrix.value, mask, scratch);
        }
    } else if (matrix.colIndex64) {
        metric_absolute_row_max<int, std::int64_t, Transposed>
            <<<blocks, kThreads, 0, stream>>>(matrix.row, matrix.col, matrix.numElements,
                matrix.rowPtr, matrix.colIndex64, matrix.value, mask, scratch);
    } else {
        metric_absolute_row_max<int, int, Transposed>
            <<<blocks, kThreads, 0, stream>>>(matrix.row, matrix.col, matrix.numElements,
                matrix.rowPtr, matrix.colIndex, matrix.value, mask, scratch);
    }
    return cudaGetLastError();
}

} // namespace

struct HPRLP_sieving_metric_state {
    sparseMatrix A{};
    sparseMatrix AT{};
    cudaStream_t stream = nullptr;
    MetricScratch *scratch = nullptr;
    double global = std::numeric_limits<double>::quiet_NaN();
    char error[192]{};
};

namespace {

bool record_cuda(HPRLP_sieving_metric_state *state, cudaError_t result,
                 const char *operation) {
    if (result == cudaSuccess) return true;
    std::snprintf(state->error, sizeof(state->error), "%s: %s", operation,
                  cudaGetErrorString(result));
    return false;
}

bool valid_workspace(HPRLP_sieving_metric_state *state,
                     const HPRLP_workspace_gpu *workspace) {
    if (!state) return false;
    if (!workspace || !workspace->A || !workspace->AT ||
        workspace->m != state->A.row || workspace->n != state->A.col ||
        workspace->stream != state->stream ||
        !same_storage(*workspace->A, state->A) ||
        !same_storage(*workspace->AT, state->AT)) {
        std::snprintf(state->error, sizeof(state->error),
                      "canonical matrix storage or stream changed after metric creation");
        return false;
    }
    return true;
}

double compute_bound(HPRLP_sieving_metric_state *state, const std::uint8_t *mask) {
    const double invalid = std::numeric_limits<double>::quiet_NaN();
    if (!record_cuda(state, cudaMemsetAsync(state->scratch, 0, sizeof(MetricScratch),
                                           state->stream), "clear metric scratch")) return invalid;
    if (mask && state->A.col > 0) {
        const int blocks = static_cast<int>(std::min<std::int64_t>(
            (static_cast<std::int64_t>(state->A.col) + kThreads - 1) / kThreads, 4096));
        validate_metric_mask<<<blocks, kThreads, 0, state->stream>>>(
            mask, state->A.col, state->scratch);
        if (!record_cuda(state, cudaGetLastError(), "validate metric mask")) return invalid;
    }
    if (!record_cuda(state, launch_metric_rows<false>(state->A, mask, state->scratch,
                                                     state->stream), "bound matrix rows") ||
        !record_cuda(state, launch_metric_rows<true>(state->AT, mask, state->scratch,
                                                    state->stream), "bound matrix columns")) return invalid;
    finish_metric_bound<<<1, 1, 0, state->stream>>>(state->scratch, mask == nullptr);
    if (!record_cuda(state, cudaGetLastError(), "finish metric bound")) return invalid;
    MetricScratch result{};
    if (!record_cuda(state, cudaMemcpyAsync(&result, state->scratch, sizeof(result),
                                            cudaMemcpyDeviceToHost, state->stream),
                     "read metric bound") ||
        !record_cuda(state, cudaStreamSynchronize(state->stream), "synchronize metric bound")) return invalid;
    if (result.error != 0 || !std::isfinite(result.bound)) {
        std::snprintf(state->error, sizeof(state->error),
                      "invalid metric input or unrepresentable bound (flags=%d)", result.error);
        return invalid;
    }
    state->error[0] = '\0';
    return result.bound;
}

} // namespace

HPRLP_sieving_metric_state *hprlp_sieving_metric_create(
    const HPRLP_workspace_gpu *workspace) {
    if (!workspace || !valid_matrix(workspace->A, workspace->m, workspace->n) ||
        !valid_matrix(workspace->AT, workspace->n, workspace->m) ||
        workspace->A->numElements != workspace->AT->numElements) return nullptr;
    auto *state = new (std::nothrow) HPRLP_sieving_metric_state;
    if (!state) return nullptr;
    state->A = *workspace->A;
    state->AT = *workspace->AT;
    state->stream = workspace->stream;
    if (cudaMalloc(&state->scratch, sizeof(MetricScratch)) != cudaSuccess) {
        delete state;
        return nullptr;
    }
    return state;
}

void hprlp_sieving_metric_destroy(HPRLP_sieving_metric_state *state) {
    if (!state) return;
    if (state->scratch) cudaFree(state->scratch);
    delete state;
}

HPRLP_FLOAT hprlp_sieving_metric_global_bound(
    HPRLP_sieving_metric_state *state, const HPRLP_workspace_gpu *workspace) {
    if (!valid_workspace(state, workspace)) return std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(state->global)) state->global = compute_bound(state, nullptr);
    else state->error[0] = '\0';
    return state->global;
}

HPRLP_FLOAT hprlp_sieving_metric_masked_bound(
    HPRLP_sieving_metric_state *state, const HPRLP_workspace_gpu *workspace,
    const std::uint8_t *mask) {
    if (!valid_workspace(state, workspace)) return std::numeric_limits<double>::quiet_NaN();
    if (!mask && workspace->n != 0) {
        std::snprintf(state->error, sizeof(state->error), "missing column mask");
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double global = hprlp_sieving_metric_global_bound(state, workspace);
    if (!std::isfinite(global)) return global;
    if (workspace->n == 0) return 0.0;
    const double bound = compute_bound(state, mask);
    return std::isfinite(bound) ? std::min(bound, global) : bound;
}

bool hprlp_sieving_metric_select_lambda(
    HPRLP_FLOAT global, HPRLP_FLOAT sieved_bound, HPRLP_FLOAT rho,
    HPRLP_FLOAT previous, HPRLP_FLOAT *selected) {
    if (!selected) return false;
    *selected = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(global) || global <= 0.0 || !std::isfinite(sieved_bound) ||
        sieved_bound < 0.0 || sieved_bound > global || !std::isfinite(rho) ||
        rho < 0.0 || rho >= 1.0 || !std::isfinite(previous) ||
        previous < 0.0 || previous > global) return false;
    if (rho == 0.0 || sieved_bound == global || previous == global) {
        *selected = global;
        return true;
    }
    // Each arithmetic operation is isolated by nextafter. One successor is
    // an upper bound under any IEEE rounding mode, including gradual underflow.
    // The Note's blend is local + (1-rho)*(global-local). Round the complement
    // upward too: rounding 1-rho to nearest could otherwise lower the bound.
    // Capping the difference, contribution and final value by global is safe:
    // each cap is independently an upper bound on the exact quantity.
    const double infinity = std::numeric_limits<double>::infinity();
    const double difference = std::min(global, std::nextafter(global - sieved_bound, infinity));
    const double global_weight = std::min(1.0, std::nextafter(1.0 - rho, infinity));
    const double contribution = std::min(global, std::nextafter(global_weight * difference, infinity));
    const double blend = std::min(global, std::nextafter(sieved_bound + contribution, infinity));
    *selected = std::max(previous, blend);
    return std::isfinite(*selected) && *selected > 0.0;
}

const char *hprlp_sieving_metric_error(const HPRLP_sieving_metric_state *state) {
    return state ? state->error : "invalid or unallocated metric state";
}
