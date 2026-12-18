#include "row_sieving.cuh"
#include "entry_policy.h"
#include "sieved_lambda.cuh"
#include "../../kernels/row_sieving_kernels.cuh"
#include "../../kernels/cuda_check.h"
#include "../../kernels/shared/vector_kernels.cuh"
#include "../../../gpu/memory/compressible_memory.h"
#include "../../state/preprocessing/preprocess.h"
#include "../../state/spmvop.h"
#include "../graph/graph_batch_policy.h"
#include "../iteration/main_iterate.h"
#include "../graph/solver_cuda_graph.h"

#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
// Retained-row admission: strictly below one half.
bool admitted(int rows, int m) { return 2LL * rows < m; }
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
void sparse_check(cusparseStatus_t status, const char *operation) {
    if (status != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuSPARSE status " +
                                 std::to_string(static_cast<int>(status)));
}
template<class T> void allocate(T **pointer, std::size_t count) {
    CUDA_CHECK(hprlp_device_malloc_capacity(reinterpret_cast<void **>(pointer),
                          std::max<std::size_t>(count, 1) * sizeof(T)));
}
void free_matrix(sparseMatrix *matrix) {
    hprlp_device_free(matrix->rowPtr);
    hprlp_device_free(matrix->rowPtr64);
    hprlp_device_free(matrix->colIndex);
    hprlp_device_free(matrix->colIndex64);
    hprlp_device_free(matrix->value);
    *matrix = sparseMatrix{};
}
struct Product {
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnVecDescr_t input = nullptr;
    cusparseDnVecDescr_t output = nullptr;
    HPRLP_spmvop operation{};
    int rows = 0;
    HPRLP_FLOAT *out = nullptr;
    bool nonempty = false;
};
void destroy_product(Product *product) {
    hprlp_destroy_spmvop(&product->operation);
    if (product->input) cusparseDestroyDnVec(product->input);
    if (product->output) cusparseDestroyDnVec(product->output);
    if (product->matrix) cusparseDestroySpMat(product->matrix);
    *product = Product{};
}
void prepare_product(Product *product, cusparseHandle_t handle,
    sparseMatrix *matrix, HPRLP_FLOAT *input, HPRLP_FLOAT *output) {
    product->rows = matrix->row;
    product->out = output;
    product->nonempty = matrix->row > 0 && matrix->col > 0 &&
                        matrix->numElements > 0;
    if (!product->nonempty) return;
    sparse_check(cusparseCreateCsr(&product->matrix,
        matrix->row, matrix->col, matrix->numElements,
        hprlp_sparse_row_offsets(matrix), hprlp_sparse_column_indices(matrix),
        matrix->value, matrix->rowPtr64 ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
        matrix->colIndex64 ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I,
        CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F), "row-sieving CSR");
    sparse_check(cusparseCreateDnVec(&product->input, matrix->col,
                                    input, CUDA_R_64F), "row-sieving input");
    sparse_check(cusparseCreateDnVec(&product->output, matrix->row,
                                    output, CUDA_R_64F), "row-sieving output");
    sparse_check(hprlp_prepare_spmvop(handle, product->matrix, product->input,
        product->output, product->output, CUDA_R_64F, &product->operation),
        "row-sieving prepare SpMV");
}
void product(Product &p, cusparseHandle_t handle) {
    // Zero-operator outputs are initialized once on build and remain read-only
    // during iterations. No repeated O(n) clear is needed for empty support.
    if (!p.nonempty) return;
    const HPRLP_FLOAT one = 1.0, zero = 0.0;
    sparse_check(hprlp_run_spmvop(handle, p.operation, &one, &zero,
        p.input, p.output, p.output), "row-sieving SpMV");
}
} // namespace

struct HPRLP_row_sieving_state {
    int m = 0, n = 0;
    bool active = false, epoch_started = false, epoch_disabled = false;
    bool physical_built = false, narrow_source = false;
    int retained = 0;
    HPRLP_FLOAT epoch_sigma = 0.0, epoch_lambda = 0.0;
    HPRLP_FLOAT iteration_lambda = 0.0;
    int metric_epoch = -1;
    bool normal_pending = false, metric_valid = false, metric_engaged = false;
    long long support_revision = 0, estimate_revision = -1;
    HPRLP_sieved_lambda_workspace *lambda_workspace = nullptr;
    HPRLP_sieved_lambda_estimate lambda_estimate{};
    long long lambda_estimates = 0, lambda_iterations = 0;
    long long lambda_activations = 0, lambda_retries = 0;
    double lambda_time = 0.0;
    long long normals = 0, sieved = 0, rebuilds = 0, reuses = 0;
    long long appends = 0, repacks = 0, transposes = 0, plan_rebuilds = 0;
    long long capacity_grows = 0, graph_captures = 0, state_gathers = 0;
    long long nnz_capacity = 0, nnz_at_repack = 0;
    long long minimum_active_nnz = std::numeric_limits<long long>::max();
    long double row_work = 0, nnz_work = 0;
    double build_time = 0.0, full_build_time = 0.0, append_time = 0.0;
    double repack_time = 0.0, transpose_time = 0.0, plan_time = 0.0;
    double capacity_time = 0.0, graph_time = 0.0;
    std::uint8_t *mask = nullptr, *physical_mask = nullptr;
    int *flags = nullptr, *offsets = nullptr, *indices = nullptr;
    int *changes = nullptr;
    unsigned long long *candidate_counts = nullptr;
    std::int64_t *wide_offsets = nullptr;
    HPRLP_FLOAT *sieved_y = nullptr, *sieved_ax = nullptr, *retained_aty = nullptr;
    void *scratch = nullptr, *transpose_scratch = nullptr;
    std::size_t scratch_capacity = 0, transpose_scratch_capacity = 0;
    sparseMatrix B{}, BT{};
    cusparseHandle_t handle = nullptr;
    Product forward{}, transpose{};
    cudaGraph_t graph = nullptr, batch_graph = nullptr;
    cudaGraphExec_t executable = nullptr, batch_executable = nullptr;
};

namespace {
void ensure_scratch(void **pointer, std::size_t *capacity, std::size_t size) {
    if (size <= *capacity) return;
    if (*pointer) CUDA_CHECK(cudaFree(*pointer));
    *pointer = nullptr;
    CUDA_CHECK(hprlp_device_malloc_capacity(pointer, size));
    *capacity = size;
}
void destroy_graphs(HPRLP_row_sieving_state *s) {
    if (s->executable) CUDA_CHECK(cudaGraphExecDestroy(s->executable));
    if (s->batch_executable) CUDA_CHECK(cudaGraphExecDestroy(s->batch_executable));
    if (s->graph) CUDA_CHECK(cudaGraphDestroy(s->graph));
    if (s->batch_graph) CUDA_CHECK(cudaGraphDestroy(s->batch_graph));
    s->executable = s->batch_executable = nullptr;
    s->graph = s->batch_graph = nullptr;
}
void invalidate_consumers(HPRLP_row_sieving_state *s) {
    // All graphs and descriptors borrow CSR/vector storage. The caller first
    // completes its stream, then destroys these consumers before any rewrite.
    destroy_graphs(s);
    destroy_product(&s->forward);
    destroy_product(&s->transpose);
}
void release_physical(HPRLP_row_sieving_state *s) {
    invalidate_consumers(s);
    free_matrix(&s->B);
    free_matrix(&s->BT);
    s->physical_built = false;
}
void check_workspace(const HPRLP_row_sieving_state *s,
                     const HPRLP_workspace_gpu *ws) {
    if (!s || !ws || s->m != ws->m || s->n != ws->n)
        throw std::runtime_error("row-sieving workspace dimensions changed");
    if (!std::isfinite(ws->lambda_max) || ws->lambda_max <= 0 ||
        !std::isfinite(ws->iteration_lambda) || ws->iteration_lambda <= 0 ||
        ws->iteration_lambda > ws->lambda_max)
        throw std::runtime_error("invalid row-sieving iteration metric");
}
void scan_flags(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws) {
    std::size_t bytes = 0;
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, s->flags,
        s->offsets, s->m, ws->stream));
    ensure_scratch(&s->scratch, &s->scratch_capacity, bytes);
    CUDA_CHECK(cub::DeviceScan::ExclusiveSum(s->scratch, bytes, s->flags,
        s->offsets, s->m, ws->stream));
}
void make_mapping(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws,
                  int begin) {
    hprlp_row_mark_additions(s->mask,
        begin > 0 ? s->physical_mask : nullptr, s->flags, s->m, ws->stream);
    scan_flags(s, ws);
    hprlp_row_scatter_indices(s->flags, s->offsets, s->indices,
                              s->m, begin, ws->stream);
}
std::int64_t make_offsets(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws, int begin, std::int64_t previous_nnz) {
    const int count = s->retained - begin;
    std::int64_t *const offsets = s->wide_offsets + begin;
    hprlp_row_lengths(ws->A, s->indices + begin, offsets, count, ws->stream);
    if (count > 0) {
        std::size_t bytes = 0;
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, bytes,
            offsets + 1, offsets + 1, count, ws->stream));
        ensure_scratch(&s->scratch, &s->scratch_capacity, bytes);
        CUDA_CHECK(cub::DeviceScan::InclusiveSum(s->scratch, bytes,
            offsets + 1, offsets + 1, count, ws->stream));
    }
    hprlp_row_add_offset(offsets, count + 1, previous_nnz, ws->stream);
    std::int64_t nnz = 0;
    CUDA_CHECK(cudaMemcpyAsync(&nnz, s->wide_offsets + s->retained,
        sizeof(nnz), cudaMemcpyDeviceToHost, ws->stream));
    CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    if (nnz < previous_nnz || nnz > ws->A->numElements)
        throw std::runtime_error("invalid row-sieving selected NNZ");
    return nnz;
}
template<class T> void grow_buffer(T **buffer, std::size_t live,
                                   std::size_t capacity, cudaStream_t stream) {
    T *replacement = nullptr;
    allocate(&replacement, capacity);
    try {
        if (live > 0) CUDA_CHECK(cudaMemcpyAsync(replacement, *buffer,
            live * sizeof(T), cudaMemcpyDeviceToDevice, stream));
        // These are ordinary cudaMalloc allocations. cudaFree completes any
        // queued prefix copy before retiring the old storage.
        CUDA_CHECK(cudaFree(*buffer));
    } catch (...) {
        cudaFree(replacement);
        throw;
    }
    *buffer = replacement;
}
void ensure_narrow_capacity(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws, std::int64_t nnz, bool preserve) {
    const auto started = Clock::now();
    if (!s->B.rowPtr)
        allocate(&s->B.rowPtr, static_cast<std::size_t>(s->m) + 1);
    if (!s->BT.rowPtr)
        allocate(&s->BT.rowPtr, static_cast<std::size_t>(s->n) + 1);
    const long long next = nnz <= s->nnz_capacity ? s->nnz_capacity :
        std::min<long long>(ws->A->numElements,
            std::max<long long>(nnz, std::max<long long>(256,
                s->nnz_capacity + (s->nnz_capacity + 1) / 2)));
    if (next > s->nnz_capacity || !s->B.value) {
        const std::size_t live = preserve
            ? static_cast<std::size_t>(s->B.numElements) : 0;
        grow_buffer(&s->B.colIndex, live, next, ws->stream);
        grow_buffer(&s->B.value, live, next, ws->stream);
        // BT is regenerated; never copy its old entries.
        grow_buffer(&s->BT.colIndex, 0, next, ws->stream);
        grow_buffer(&s->BT.value, 0, next, ws->stream);
        if (next > s->nnz_capacity) ++s->capacity_grows;
        s->nnz_capacity = next;
    }
    s->capacity_time += elapsed(started);
}
void transpose_narrow(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws) {
    s->BT.row = s->n; s->BT.col = s->retained;
    s->BT.numElements = s->B.numElements;
    if (s->B.numElements == 0) {
        CUDA_CHECK(cudaMemsetAsync(s->BT.rowPtr, 0,
            (static_cast<std::size_t>(s->n) + 1) * sizeof(int), ws->stream));
        return;
    }
    std::size_t bytes = 0;
    constexpr auto algorithm = CUSPARSE_CSR2CSC_ALG1;
    sparse_check(cusparseCsr2cscEx2_bufferSize(s->handle,
        s->B.row, s->B.col, static_cast<int>(s->B.numElements),
        s->B.value, s->B.rowPtr, s->B.colIndex,
        s->BT.value, s->BT.rowPtr, s->BT.colIndex, CUDA_R_64F,
        CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, algorithm, &bytes),
        "row-sieving transpose buffer size");
    ensure_scratch(&s->transpose_scratch, &s->transpose_scratch_capacity, bytes);
    sparse_check(cusparseCsr2cscEx2(s->handle,
        s->B.row, s->B.col, static_cast<int>(s->B.numElements),
        s->B.value, s->B.rowPtr, s->B.colIndex,
        s->BT.value, s->BT.rowPtr, s->BT.colIndex, CUDA_R_64F,
        CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, algorithm,
        s->transpose_scratch), "row-sieving transpose");
}
void build_wide_storage(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws, std::int64_t nnz) {
    // A wide source always retains the complete generic rebuild fallback.
    // Keep wide offsets even when the selected support is small, so this path
    // is directly testable without allocating billions of nonzeros.
    free_matrix(&s->B); free_matrix(&s->BT);
    s->B.row = s->retained; s->B.col = s->n; s->B.numElements = nnz;
    const bool wide = ws->A->rowPtr64 || nnz > std::numeric_limits<int>::max();
    if (wide) {
        allocate(&s->B.rowPtr64, static_cast<std::size_t>(s->retained) + 1);
        CUDA_CHECK(cudaMemcpyAsync(s->B.rowPtr64, s->wide_offsets,
            (static_cast<std::size_t>(s->retained) + 1) * sizeof(std::int64_t),
            cudaMemcpyDeviceToDevice, ws->stream));
    } else {
        allocate(&s->B.rowPtr, static_cast<std::size_t>(s->retained) + 1);
        hprlp_row_narrow_offsets(s->wide_offsets, s->B.rowPtr,
                                 s->retained + 1, ws->stream);
    }
    if (wide && (ws->A->colIndex64 || !HPRLP_HAS_CUSPARSE_SPMVOP))
        allocate(&s->B.colIndex64, static_cast<std::size_t>(nnz));
    else allocate(&s->B.colIndex, static_cast<std::size_t>(nnz));
    allocate(&s->B.value, static_cast<std::size_t>(nnz));
    hprlp_row_copy_csr(ws->A, s->indices, &s->B, 0, ws->stream);
    // The general stable-transpose helper uses the default stream. Complete
    // its producer before that handoff; the helper completes its own output.
    CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    if (nnz > s->nnz_capacity) ++s->capacity_grows;
    s->nnz_capacity = nnz;
}
void maintain_support(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws,
                       int added, int removed) {
    CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    const auto started = Clock::now();
    const int previous_rows = s->B.row;
    const std::int64_t previous_nnz = s->B.numElements;
    bool append = s->physical_built && s->narrow_source && removed == 0 &&
        added > 0 && static_cast<long long>(previous_rows) + added == s->retained;
    invalidate_consumers(s);
    int begin = append ? previous_rows : 0;
    make_mapping(s, ws, begin);
    std::int64_t nnz = make_offsets(s, ws, begin, append ? previous_nnz : 0);
    bool repack = false;
    if (append) {
        const long long growth = nnz - s->nnz_at_repack;
        repack = growth > 0 && (s->nnz_at_repack == 0 ||
            growth >= (s->nnz_at_repack + 3) / 4);
        if (repack) {
            // Repacking only changes physical ordering. The already selected
            // nested mathematical mask remains untouched.
            begin = 0;
            make_mapping(s, ws, 0);
            nnz = make_offsets(s, ws, 0, 0);
        }
    }
    if (s->narrow_source) {
        ensure_narrow_capacity(s, ws, nnz, append && !repack);
        s->B.row = s->retained; s->B.col = s->n; s->B.numElements = nnz;
        hprlp_row_narrow_offsets(s->wide_offsets + begin, s->B.rowPtr + begin,
                                 s->retained - begin + 1, ws->stream);
        hprlp_row_copy_csr(ws->A, s->indices, &s->B, begin, ws->stream);
    } else build_wide_storage(s, ws, nnz);
    const auto transpose_started = Clock::now();
    if (s->narrow_source) transpose_narrow(s, ws);
    else if (nnz > 0) {
        sparseMatrix *transpose = nullptr;
        if (!build_stable_device_transpose(&s->B, &transpose) || !transpose)
            throw std::runtime_error("row-sieving transpose construction failed");
        s->BT = *transpose;
        delete transpose;
    } else {
        s->BT.row = s->n; s->BT.col = s->retained;
    }
    s->transpose_time += elapsed(transpose_started);
    ++s->transposes;
    const auto plan_started = Clock::now();
    prepare_product(&s->forward, s->handle, &s->B, ws->x_hat, s->sieved_ax);
    prepare_product(&s->transpose, s->handle, &s->BT, s->sieved_y, s->retained_aty);
    s->plan_time += elapsed(plan_started);
    ++s->plan_rebuilds;
    if (nnz == 0) {
        CUDA_CHECK(cudaMemsetAsync(s->retained_aty, 0,
            static_cast<std::size_t>(s->n) * sizeof(HPRLP_FLOAT), ws->stream));
        if (s->retained > 0) CUDA_CHECK(cudaMemsetAsync(s->sieved_ax, 0,
            static_cast<std::size_t>(s->retained) * sizeof(HPRLP_FLOAT), ws->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(s->physical_mask, s->mask,
        static_cast<std::size_t>(s->m), cudaMemcpyDeviceToDevice, ws->stream));
    CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    s->physical_built = true;
    ++s->support_revision;
    const double seconds = elapsed(started);
    s->build_time += seconds;
    if (append && !repack) { ++s->appends; s->append_time += seconds; }
    else {
        ++s->rebuilds;
        s->full_build_time += seconds;
        s->nnz_at_repack = nnz;
        if (repack) { ++s->repacks; s->repack_time += seconds; }
    }
}
void enqueue_updates(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws) {
    product(s->transpose, s->handle);
    hprlp_row_update_x(ws, s->retained_aty);
    product(s->forward, s->handle);
    hprlp_row_update_y(ws, s->indices, s->sieved_ax, s->sieved_y, s->retained);
}
void capture(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws) {
    const auto started = Clock::now();
    CUDA_CHECK(cudaStreamBeginCapture(ws->stream, cudaStreamCaptureModeGlobal));
    enqueue_updates(s, ws);
    advance_halpern_factors(ws);
    CUDA_CHECK(cudaStreamEndCapture(ws->stream, &s->graph));
    if(!hprlp_instantiate_graph_if_capacity(&s->executable,s->graph,"row_sieved")) {
        ++s->graph_captures;s->graph_time+=elapsed(started);return;
    }
    CUDA_CHECK(cudaStreamBeginCapture(ws->stream, cudaStreamCaptureModeGlobal));
    HPRLP_FLOAT *const canonical = ws->halpern_factors;
    prepare_halpern_factor_batch_kernel<<<1, 1, 0, ws->stream>>>(
        ws->halpern_inner, canonical, ws->halpern_factor_batch,
        HPRLP_NORMAL_GRAPH_BATCH_SIZE);
    for (int i = 0; i < HPRLP_NORMAL_GRAPH_BATCH_SIZE; ++i) {
        ws->halpern_factors = ws->halpern_factor_batch + 2 * i;
        enqueue_updates(s, ws);
    }
    ws->halpern_factors = canonical;
    CUDA_CHECK(cudaStreamEndCapture(ws->stream, &s->batch_graph));
    (void)hprlp_instantiate_graph_if_capacity(&s->batch_executable,s->batch_graph,"row_sieved_batch");
    ++s->graph_captures; // One event constructs both single and batch graphs.
    s->graph_time += elapsed(started);
}
} // namespace

HPRLP_row_sieving_state *hprlp_create_row_sieving(HPRLP_workspace_gpu *ws) {
    if (!ws || !ws->A || ws->m < 0 || ws->n < 0)
        throw std::runtime_error("row sieving needs the full A");
    auto *s = new HPRLP_row_sieving_state{};
    s->m = ws->m; s->n = ws->n; s->retained = ws->m;
    s->narrow_source = !ws->A->rowPtr64 && !ws->A->colIndex64 &&
        ws->A->numElements <= std::numeric_limits<int>::max();
    try {
        allocate(&s->mask, s->m); allocate(&s->physical_mask, s->m);
        allocate(&s->flags, s->m); allocate(&s->offsets, s->m);
        allocate(&s->indices, s->m);
        allocate(&s->wide_offsets, static_cast<std::size_t>(s->m) + 1);
        allocate(&s->changes, 2); allocate(&s->candidate_counts, 4);
        allocate(&s->sieved_y, s->m); allocate(&s->sieved_ax, s->m);
        allocate(&s->retained_aty, s->n);
        CUDA_CHECK(cudaMemsetAsync(s->mask, 1, static_cast<std::size_t>(s->m), ws->stream));
        CUDA_CHECK(cudaMemsetAsync(s->physical_mask, 1, static_cast<std::size_t>(s->m), ws->stream));
        sparse_check(cusparseCreate(&s->handle), "row-sieving handle");
        sparse_check(cusparseSetStream(s->handle, ws->stream), "row-sieving stream");
    } catch (...) {
        hprlp_destroy_row_sieving(s, ws);
        throw;
    }
    return s;
}
void hprlp_destroy_row_sieving(HPRLP_row_sieving_state *s,
                              HPRLP_workspace_gpu *ws) {
    if (!s) return;
    if (ws) CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    release_physical(s);
    hprlp_free_sieved_lambda_workspace(s->lambda_workspace);
    if (s->handle) cusparseDestroy(s->handle);
    cudaFree(s->mask); cudaFree(s->physical_mask);
    cudaFree(s->flags); cudaFree(s->offsets); cudaFree(s->indices);
    cudaFree(s->wide_offsets); cudaFree(s->changes); cudaFree(s->candidate_counts);
    cudaFree(s->sieved_y); cudaFree(s->sieved_ax); cudaFree(s->retained_aty);
    cudaFree(s->scratch); cudaFree(s->transpose_scratch);
    delete s;
}
void hprlp_reset_row_sieving(HPRLP_row_sieving_state *s,
                            HPRLP_workspace_gpu *ws) {
    if (!s) return;
    if (!ws || s->m != ws->m || s->n != ws->n)
        throw std::runtime_error("row-sieving reset workspace mismatch");
    s->active = false; s->epoch_started = false; s->epoch_disabled = false;
    s->normal_pending = false; s->metric_valid = false; s->metric_engaged = false;
    s->iteration_lambda = ws->lambda_max;
    s->metric_epoch = -1;
    s->retained = s->m;
    // R may shrink only here. Physical storage is independent and can be
    // reused if the first normal in the new epoch selects exactly the same R.
    CUDA_CHECK(cudaMemsetAsync(s->mask, 1, static_cast<std::size_t>(s->m), ws->stream));
}
namespace {
// Selection is shared by fixed-global post-Y and Algorithm 11.2 pre-Y paths.
// The latter tests the full product against K without consulting a stale Y.
bool select_normal_rows(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws, int r, bool allow_sieved, bool from_product,
    bool require_small_support) {
    check_workspace(s, ws);
    if (r < 0 || (!s->epoch_started && r != 0))
        throw std::runtime_error("row sieving requires a k0=0 normal after reset");
    ++s->normals;
    if (s->epoch_disabled) return false;
    const bool first = !s->epoch_started;
    if (first) {
        s->epoch_sigma = ws->sigma; s->epoch_lambda = ws->lambda_max;
        s->metric_epoch = ws->sieved_lambda_epoch;
    } else if (ws->sigma != s->epoch_sigma || ws->lambda_max != s->epoch_lambda) {
        throw std::runtime_error("row-sieving metric changed without an epoch reset");
    }
    s->epoch_started = true;
    if (!allow_sieved) {
        hprlp_disable_row_sieving_for_epoch(s, ws);
        return true;
    }
    if (s->m == 0 || s->n == 0) {
        hprlp_disable_row_sieving_for_epoch(s, ws);
        return true;
    }
    const HPRLP_FLOAT *values = from_product ? ws->Ax : ws->y_bar;
    const HPRLP_FLOAT *lower = from_product ? ws->AL : nullptr;
    const HPRLP_FLOAT *upper = from_product ? ws->AU : nullptr;
    bool all_candidates = true;
    if (first && s->physical_built) {
        CUDA_CHECK(cudaMemsetAsync(s->candidate_counts, 0,
            4 * sizeof(unsigned long long), ws->stream));
        hprlp_row_count_candidates(ws->A, s->physical_mask, values,
            ws->last_y, s->candidate_counts, ws->stream, lower, upper);
        unsigned long long counts[4]{};
        CUDA_CHECK(cudaMemcpyAsync(counts, s->candidate_counts, sizeof(counts),
                                   cudaMemcpyDeviceToHost, ws->stream));
        CUDA_CHECK(cudaStreamSynchronize(ws->stream));
        const unsigned long long total = ws->A->numElements;
        if (counts[1] > counts[0] || counts[0] > total ||
            counts[2] > static_cast<unsigned long long>(s->m) ||
            counts[3] > static_cast<unsigned long long>(s->m))
            throw std::runtime_error("invalid row-sieving restart candidate counts");
        const unsigned long long saved = counts[0] - counts[1];
        const unsigned long long kept_nnz = total - counts[1];
        const auto can_enter = [&](int retained) {
            return admitted(retained, s->m) && (!require_small_support ||
                hprlp_sieving_small_support(retained, s->m));
        };
        const bool admission_recovery =
            !can_enter(static_cast<int>(counts[3])) &&
             can_enter(static_cast<int>(counts[2]));
        // C is all newly legal zero-anchor/zero-bar rows; Q=C intersect
        // cached-deleted. Q can reuse/extend the old support. Only choose C
        // for positive >=40% NNZ savings, or to recover sieved admission.
        // Quotient/remainder avoids overflowing the wide NNZ count.
        const unsigned long long minimum_saved_nnz =
            2 * (kept_nnz / 5) + (2 * (kept_nnz % 5) + 4) / 5;
        all_candidates = admission_recovery ||
            (saved > 0 && saved >= minimum_saved_nnz);
    }
    CUDA_CHECK(cudaMemsetAsync(s->changes, 0, 2 * sizeof(int), ws->stream));
    hprlp_row_select(s->mask, s->physical_mask, values, ws->last_y,
        s->flags, s->changes, s->m, first, all_candidates, ws->stream, lower, upper);
    int changes[2]{};
    CUDA_CHECK(cudaMemcpyAsync(changes, s->changes, sizeof(changes),
                               cudaMemcpyDeviceToHost, ws->stream));
    CUDA_CHECK(cudaStreamSynchronize(ws->stream));
    // The physical mask is unchanged until maintenance completes. Derive the
    // selected count from its exact additions/removals, avoiding another full
    // row reduction and device-to-host count fetch at every normal pair.
    const long long selected = (s->physical_built ? s->B.row : s->m) +
        static_cast<long long>(changes[0]) - changes[1];
    if (selected < 0 || selected > s->m)
        throw std::runtime_error("invalid row-sieving selected row count");
    s->retained = static_cast<int>(selected);
    if (!admitted(s->retained, s->m) || (require_small_support &&
        !hprlp_sieving_small_support(s->retained, s->m))) {
        hprlp_disable_row_sieving_for_epoch(s, ws);
        return true;
    }
    if (!s->physical_built || changes[0] != 0 || changes[1] != 0)
        maintain_support(s, ws, changes[0], changes[1]);
    else ++s->reuses;
    s->active = true;
    return first || changes[0] != 0 || changes[1] != 0;
}
void gather_normal_y(HPRLP_row_sieving_state *s, HPRLP_workspace_gpu *ws) {
    if (!s->active) return;
    // Gather only the completed normal pair; estimation uses its own vectors.
    hprlp_row_gather_y(ws->y, s->indices, s->sieved_y, s->retained, ws->stream);
    ++s->state_gathers;
}
} // namespace

#include "detail/row/metric.inc.cu"

void hprlp_row_sieving_after_normal(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws, int r, bool allow_sieved, bool require_small_support) {
    if (!s) return;
    if (ws->iteration_lambda != ws->lambda_max || ws->sieved_lambda_engaged ||
        s->normal_pending)
        throw std::runtime_error("local row metric requires selection before normal Y");
    if (select_normal_rows(s, ws, r, allow_sieved, false, require_small_support))
        s->metric_valid = false;
    s->metric_engaged = false;
    s->iteration_lambda = ws->lambda_max;
    gather_normal_y(s, ws);
}

void hprlp_row_sieving_before_normal_y(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws, const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals, int r, bool allow_sieved,
    bool require_small_support) {
    if (!s || !parameters) throw std::runtime_error("missing row metric state");
    if (s->normal_pending) throw std::runtime_error("unfinished row normal pair");
    const bool first = !s->epoch_started;
    s->normal_pending = true;
    const bool changed = select_normal_rows(s, ws, r, allow_sieved, true,
                                           require_small_support);
    update_row_metric(s, ws, parameters, residuals, first, changed, r);
}

void hprlp_row_sieving_finish_normal(HPRLP_row_sieving_state *s,
    HPRLP_workspace_gpu *ws) {
    check_workspace(s, ws);
    if (!s->normal_pending) throw std::runtime_error("row normal Y was not prepared");
    gather_normal_y(s, ws);
    s->normal_pending = false;
}
void hprlp_disable_row_sieving_for_epoch(HPRLP_row_sieving_state *s,
                                        HPRLP_workspace_gpu *ws) {
    if (!s) return;
    check_workspace(s, ws);
    if (!s->epoch_started)
        throw std::runtime_error("row profitability exit requires initialized k0");
    if (ws->sieved_lambda_engaged && !s->normal_pending)
        throw std::runtime_error("row metric fallback must precede normal Y");
    s->active = false;
    s->epoch_disabled = true;
    s->metric_valid = false;
    use_global_row_metric(s, ws, "sieving_exit");
    s->retained = s->m;
    CUDA_CHECK(cudaMemsetAsync(s->mask, 1, static_cast<std::size_t>(s->m), ws->stream));
}
bool hprlp_row_sieving_active(const HPRLP_row_sieving_state *s) {
    return s && s->active;
}
int hprlp_launch_row_sieving(HPRLP_row_sieving_state *s,
                             HPRLP_workspace_gpu *ws, int requested) {
    check_workspace(s, ws);
    if (!s->active || requested <= 0)
        throw std::runtime_error("inactive row-sieving launch");
    if (ws->sigma != s->epoch_sigma || ws->lambda_max != s->epoch_lambda ||
        ws->iteration_lambda != s->iteration_lambda || s->normal_pending)
        throw std::runtime_error("row-sieving metric changed between normal updates");
    if (!s->graph) capture(s, ws);
    int remaining = requested;
    while (s->batch_executable && remaining >= HPRLP_NORMAL_GRAPH_BATCH_SIZE) {
        CUDA_CHECK(cudaGraphLaunch(s->batch_executable, ws->stream));
        remaining -= HPRLP_NORMAL_GRAPH_BATCH_SIZE;
    }
    while (remaining-- > 0) {
        if(s->executable) CUDA_CHECK(cudaGraphLaunch(s->executable, ws->stream));
        else {enqueue_updates(s,ws);advance_halpern_factors(ws);}
    }
    s->minimum_active_nnz = std::min(s->minimum_active_nnz, static_cast<long long>(s->B.numElements));
    s->sieved += requested;
    s->row_work += static_cast<long double>(s->retained) * requested;
    s->nnz_work += static_cast<long double>(s->B.numElements) * requested;
    return requested;
}
HPRLP_row_sieving_view hprlp_get_row_sieving_view(
    const HPRLP_row_sieving_state *s) {
    HPRLP_row_sieving_view view;
    if (!s) return view;
    view.active = s->active; view.retained_rows = s->retained;
    view.metric_valid = s->metric_valid; view.metric_engaged = s->metric_engaged;
    view.iteration_lambda = s->iteration_lambda;
    view.sieved_lambda = s->metric_valid ? s->lambda_estimate.value : NAN;
    view.lambda_estimates = s->lambda_estimates;
    view.lambda_iterations = s->lambda_iterations;
    view.lambda_activations = s->lambda_activations;
    view.lambda_retries = s->lambda_retries;
    view.lambda_seconds = s->lambda_time;
    view.retained_nnz = s->active ? s->B.numElements : 0;
    view.normal_updates = s->normals; view.sieved_updates = s->sieved;
    view.rebuilds = s->rebuilds; view.reuses = s->reuses;
    view.appends = s->appends; view.repacks = s->repacks;
    view.transposes = s->transposes; view.plan_rebuilds = s->plan_rebuilds;
    view.capacity_grows = s->capacity_grows; view.graph_captures = s->graph_captures;
    view.state_gathers = s->state_gathers;
    view.build_seconds = s->build_time; view.full_build_seconds = s->full_build_time;
    view.append_seconds = s->append_time; view.repack_seconds = s->repack_time;
    view.transpose_seconds = s->transpose_time; view.plan_seconds = s->plan_time;
    view.capacity_seconds = s->capacity_time; view.graph_capture_seconds = s->graph_time;
    view.maintenance_seconds = s->build_time + s->graph_time;
    view.retained_mask = s->mask;
    view.retained_indices = s->physical_built ? s->indices : nullptr;
    view.physical_rows = s->physical_built ? s->B.row : 0;
    view.physical_nnz = s->physical_built ? s->B.numElements : 0;
    view.nnz_capacity = s->nnz_capacity; view.nnz_at_repack = s->nnz_at_repack;
    view.unified_support = s->narrow_source;
    view.physical_offset_bits = s->physical_built ? (s->B.rowPtr64 ? 64 : 32) : 0;
    return view;
}
void hprlp_collect_row_sieving(const HPRLP_row_sieving_state *s,
    const HPRLP_workspace_gpu *ws, HPRLP_results *results) {
    if (!s || !ws || !results) return;
    // Reuse only axis-neutral result fields. Column ratios keep their neutral
    // defaults; row-specific work and cache counts are emitted separately.
    results->sieved_activation_checks = static_cast<int>(s->normals);
    results->sieved_active_iterations = static_cast<int>(s->sieved);
    results->sieved_rebuilds = static_cast<int>(s->rebuilds);
    results->sieved_build_time = s->build_time;
    results->sieved_active_iteration_ratio = results->iter > 0
        ? static_cast<HPRLP_FLOAT>(s->sieved) / results->iter : 0.0;
    results->iteration_lambda = ws->iteration_lambda;
    results->sieved_lambda_engaged = ws->sieved_lambda_engaged;
    results->sieved_lambda_valid = s->metric_valid;
    results->sieved_lambda = s->metric_valid ? s->lambda_estimate.value : NAN;
    results->sieved_lambda_estimates = static_cast<int>(s->lambda_estimates);
    results->sieved_lambda_iterations = s->lambda_iterations;
    results->sieved_lambda_time = s->lambda_time;
    results->sieved_lambda_activations = static_cast<int>(s->lambda_activations);
    results->sieved_lambda_retries = static_cast<int>(s->lambda_retries);
}
void hprlp_accumulate_row_sieving_results(const HPRLP_row_sieving_state *s,
    const HPRLP_workspace_gpu *ws, HPRLP_results *results) {
    if (!s || !ws || !results) return;
    const long long column_iterations = results->sieved_active_iterations;
    const long long total_iterations = column_iterations + s->sieved;
    const long double full_nnz = ws->A ? ws->A->numElements : 0;
    if (total_iterations > 0 && full_nnz > 0) {
        results->sieved_average_nnz_ratio = static_cast<HPRLP_FLOAT>(
            (column_iterations * results->sieved_average_nnz_ratio +
             s->nnz_work / full_nnz) / total_iterations);
        if (s->sieved > 0) {
            const HPRLP_FLOAT row_min = s->minimum_active_nnz / full_nnz;
            results->sieved_minimum_nnz_ratio = column_iterations > 0
                ? std::min(results->sieved_minimum_nnz_ratio, row_min) : row_min;
        }
    }
    results->sieved_activation_checks += static_cast<int>(s->normals);
    results->sieved_active_iterations = static_cast<int>(total_iterations);
    results->sieved_rebuilds += static_cast<int>(s->rebuilds);
    results->sieved_build_time += s->build_time;
    results->sieved_active_iteration_ratio = results->iter > 0
        ? static_cast<HPRLP_FLOAT>(total_iterations) / results->iter : 0.0;
    results->sieved_lambda_estimates += static_cast<int>(s->lambda_estimates);
    results->sieved_lambda_iterations += s->lambda_iterations;
    results->sieved_lambda_time += s->lambda_time;
    results->sieved_lambda_activations += static_cast<int>(s->lambda_activations);
    results->sieved_lambda_retries += static_cast<int>(s->lambda_retries);
    // reset_row_sieving clears epoch_started on every direction handoff.
    if (s->epoch_started && s->metric_epoch == ws->sieved_lambda_epoch) {
        results->iteration_lambda = ws->iteration_lambda;
        results->sieved_lambda_engaged = ws->sieved_lambda_engaged;
        results->sieved_lambda_valid = s->metric_valid;
        results->sieved_lambda = s->metric_valid ? s->lambda_estimate.value : NAN;
    }
    // Explicitly column-labelled ratios/triggers retain their column meaning.
}
void hprlp_print_row_sieving(const HPRLP_row_sieving_state *s) {
    if (!s) return;
    const auto precision = std::cout.precision();
    std::cout << std::setprecision(std::numeric_limits<double>::max_digits10)
        << "[row sieving] normal_updates=" << s->normals
        << " sieved_updates=" << s->sieved << " rebuilds=" << s->rebuilds
        << " appends=" << s->appends << " repacks=" << s->repacks
        << " transposes=" << s->transposes << " plan_rebuilds=" << s->plan_rebuilds
        << " capacity_grows=" << s->capacity_grows
        << " graph_captures=" << s->graph_captures
        << " reuses=" << s->reuses << " state_gathers=" << s->state_gathers
        << " build_seconds=" << s->build_time
        << " full_build_seconds=" << s->full_build_time
        << " append_seconds=" << s->append_time << " repack_seconds=" << s->repack_time
        << " transpose_host_seconds=" << s->transpose_time
        << " plan_host_seconds=" << s->plan_time
        << " capacity_host_seconds=" << s->capacity_time
        << " graph_capture_seconds=" << s->graph_time
        << " maintenance_seconds=" << s->build_time + s->graph_time
        << " nnz_capacity=" << s->nnz_capacity
        << " nnz_at_repack=" << s->nnz_at_repack
        << " average_retained_rows=" << (s->sieved ? s->row_work / s->sieved : s->m)
        << " average_retained_nnz=" << (s->sieved ? s->nnz_work / s->sieved : 0)
        << " lambda=" << (s->metric_engaged ? "sieved" : "global")
        << " lambda_estimates=" << s->lambda_estimates
        << " lambda_iterations=" << s->lambda_iterations
        << " lambda_seconds=" << s->lambda_time
        << " nested_D=true"
        << " rebuilds_include_repacks=true appends_exclude_repacks=true"
        << " substage_times=host_submission_overlapping" << std::endl;
    std::cout.precision(precision);
}
