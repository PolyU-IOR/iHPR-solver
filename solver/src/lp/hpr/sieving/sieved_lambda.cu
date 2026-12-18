#include "sieved_lambda.cuh"
#include "../../kernels/cuda_check.h"
#include "../../../gpu/memory/compressible_memory.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <cstdio>

namespace {

__global__ void widen_sieved_lambda_indices(const int *source, std::int64_t *target,
                                          std::int64_t count) {
    for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::int64_t>(gridDim.x) * blockDim.x)
        target[i] = source[i];
}

__global__ void seed_sieved_lambda_vector(double *v, int n, double amplitude,
                                         bool preserve) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long z = static_cast<unsigned long long>(i) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    const double noise = static_cast<double>(z >> 11) * 0x1.0p-53 - 0.5;
    v[i] = (preserve ? v[i] : 0.0) + amplitude * noise;
}

// The transpose stored by row sieving may use original row indices.
// Transposing its sieved A through cuSPARSE avoids depending on that layout.
struct SievedLambdaBlock {
    cusparseSpMatDescr_t matrix = nullptr;
    cusparseDnVecDescr_t input = nullptr, product = nullptr, output = nullptr;
    void *buffer = nullptr;
    std::int64_t *widened_indices = nullptr;
    bool nonzero = false;

    ~SievedLambdaBlock() {
        if (buffer) cudaFree(buffer);
        if (input) cusparseDestroyDnVec(input);
        if (product) cusparseDestroyDnVec(product);
        if (output) cusparseDestroyDnVec(output);
        if (matrix) cusparseDestroySpMat(matrix);
        if (widened_indices) cudaFree(widened_indices);
    }

    bool prepare(cusparseHandle_t handle, const sparseMatrix &a,
                 double *v, double *temporary, double *w) {
        if (a.numElements == 0) return true;
        void *indices = const_cast<void *>(hprlp_sparse_column_indices(&a));
        auto index_type = hprlp_sparse_has_64bit_column_indices(&a)
            ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
        const auto offset_type = hprlp_sparse_has_64bit_offsets(&a)
            ? CUSPARSE_INDEX_64I : CUSPARSE_INDEX_32I;
        // Scalar SpMVOp permits 64/32 CSR, but legacy transpose SpMV used by
        // this estimator requires matching widths. Own a temporary conversion.
        if (offset_type == CUSPARSE_INDEX_64I && index_type == CUSPARSE_INDEX_32I) {
            if (static_cast<std::uint64_t>(a.numElements) >
                std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t)) return false;
            if (hprlp_device_malloc_capacity(&widened_indices,
                           static_cast<std::size_t>(a.numElements) * sizeof(std::int64_t)) != cudaSuccess) {
                cudaGetLastError();
                return false; // The caller retains the global lambda on OOM.
            }
            cudaStream_t stream = nullptr;
            CUSPARSE_CHECK(cusparseGetStream(handle, &stream));
            const int blocks = static_cast<int>(std::min<std::int64_t>(
                (a.numElements + 255) / 256, 65535));
            widen_sieved_lambda_indices<<<blocks, 256, 0, stream>>>(
                a.colIndex, widened_indices, a.numElements);
            CUDA_CHECK(cudaGetLastError());
            indices = widened_indices;
            index_type = CUSPARSE_INDEX_64I;
        }
        nonzero = true;
        CUSPARSE_CHECK(cusparseCreateCsr(
            &matrix, a.row, a.col, a.numElements,
            const_cast<void *>(hprlp_sparse_row_offsets(&a)), indices, a.value,
            offset_type, index_type, CUSPARSE_INDEX_BASE_ZERO,
            CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&input, a.col, v, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&product, a.row, temporary, CUDA_R_64F));
        CUSPARSE_CHECK(cusparseCreateDnVec(&output, a.col, w, CUDA_R_64F));
        const double one = 1.0, zero = 0.0;
        size_t forward_bytes = 0, transpose_bytes = 0;
        CUSPARSE_CHECK(cusparseSpMV_bufferSize(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, input,
            &zero, product, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, &forward_bytes));
        CUSPARSE_CHECK(cusparseSpMV_bufferSize(
            handle, CUSPARSE_OPERATION_TRANSPOSE, &one, matrix, product,
            &one, output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, &transpose_bytes));
        const size_t bytes = std::max(forward_bytes, transpose_bytes);
        if (bytes) CUDA_CHECK(hprlp_device_malloc_capacity(&buffer, bytes));
        return true;
    }

    void multiply(cusparseHandle_t handle, bool accumulate) {
        if (!nonzero) return;
        const double one = 1.0, zero = 0.0, beta = accumulate ? 1.0 : 0.0;
        CUSPARSE_CHECK(cusparseSpMV(
            handle, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, matrix, input,
            &zero, product, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, buffer));
        CUSPARSE_CHECK(cusparseSpMV(
            handle, CUSPARSE_OPERATION_TRANSPOSE, &one, matrix, product,
            &beta, output, CUDA_R_64F, CUSPARSE_SPMV_CSR_ALG2, buffer));
    }
};

bool valid_block(const sparseMatrix &a, int dimension) {
    return a.row >= 0 && a.col == dimension && a.numElements >= 0 &&
        (a.numElements == 0 || (a.row > 0 && a.col > 0 &&
         hprlp_sparse_row_offsets(&a) && hprlp_sparse_column_indices(&a) && a.value));
}

} // namespace

struct HPRLP_sieved_lambda_workspace {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cusparseHandle_t sparse = nullptr;
    bool owns_blas=false,owns_sparse=false;
    double *vector = nullptr, *next = nullptr, *temporary = nullptr;
    int dimension = 0, temporary_capacity = 0;
    bool warm = false;

    ~HPRLP_sieved_lambda_workspace() {
        cudaFree(vector);
        cudaFree(next);
        cudaFree(temporary);
        if (blas && owns_blas) cublasDestroy(blas);
        if (sparse && owns_sparse) cusparseDestroy(sparse);
    }
};

HPRLP_sieved_lambda_workspace *hprlp_create_sieved_lambda_workspace(
        cudaStream_t stream,cublasHandle_t borrowed_blas,cusparseHandle_t borrowed_sparse,
        bool print_debug_info) {
    auto w = std::make_unique<HPRLP_sieved_lambda_workspace>();
    w->stream = stream;
    if(borrowed_blas) {
        cudaStream_t active=nullptr;cublasPointerMode_t mode;
        CUBLAS_CHECK(cublasGetStream(borrowed_blas,&active));
        CUBLAS_CHECK(cublasGetPointerMode(borrowed_blas,&mode));
        if(active!=stream || mode!=CUBLAS_POINTER_MODE_HOST)
            throw std::invalid_argument("sieved lambda requires same-stream host-mode cuBLAS");
        w->blas=borrowed_blas;
    } else {
        CUBLAS_CHECK(cublasCreate(&w->blas));w->owns_blas=true;
        CUBLAS_CHECK(cublasSetStream(w->blas, stream));
    }
    if(borrowed_sparse) {
        cudaStream_t active=nullptr;cusparsePointerMode_t mode;
        CUSPARSE_CHECK(cusparseGetStream(borrowed_sparse,&active));
        CUSPARSE_CHECK(cusparseGetPointerMode(borrowed_sparse,&mode));
        if(active!=stream || mode!=CUSPARSE_POINTER_MODE_HOST)
            throw std::invalid_argument("sieved lambda requires same-stream host-mode cuSPARSE");
        w->sparse=borrowed_sparse;
    } else {
        CUSPARSE_CHECK(cusparseCreate(&w->sparse));w->owns_sparse=true;
        CUSPARSE_CHECK(cusparseSetStream(w->sparse, stream));
    }
    if(print_debug_info && (borrowed_blas || borrowed_sparse))
        std::fprintf(stderr,"SIEVED_LAMBDA_HANDLE_MODE borrowed_blas=%d borrowed_sparse=%d\n",int(bool(borrowed_blas)),int(bool(borrowed_sparse)));
    return w.release();
}

void hprlp_free_sieved_lambda_workspace(HPRLP_sieved_lambda_workspace *w) {
    delete w;
}

HPRLP_sieved_lambda_estimate hprlp_estimate_sieved_lambda(
    HPRLP_sieved_lambda_workspace *w, const sparseMatrix &base,
    const sparseMatrix *delta, int max_iterations, HPRLP_FLOAT tolerance,
    HPRLP_FLOAT rejection_cutoff) {
    HPRLP_sieved_lambda_estimate result;
    const int n = base.col;
    if (!w || n < 0 || !valid_block(base, n) ||
        (delta && !valid_block(*delta, n)) || max_iterations <= 0 ||
        !std::isfinite(tolerance) || tolerance <= 0.0 ||
        std::isnan(rejection_cutoff) || rejection_cutoff < 0.0) return result;
    if (n == 0 || (base.numElements == 0 && (!delta || delta->numElements == 0))) {
        result.status = HPRLP_sieved_lambda_status::Converged;
        result.value = 0.0;
        w->warm = false;
        return result;
    }
    if (w->dimension != n) {
        CUDA_CHECK(cudaFree(w->vector)); w->vector = nullptr;
        CUDA_CHECK(cudaFree(w->next)); w->next = nullptr;
        w->dimension = 0;
        w->warm = false;
        CUDA_CHECK(hprlp_device_malloc_capacity(&w->vector, static_cast<size_t>(n) * sizeof(double)));
        CUDA_CHECK(hprlp_device_malloc_capacity(&w->next, static_cast<size_t>(n) * sizeof(double)));
        w->dimension = n;
    }
    const int rows = std::max(base.row, delta ? delta->row : 0);
    if (rows > w->temporary_capacity) {
        CUDA_CHECK(cudaFree(w->temporary)); w->temporary = nullptr;
        w->temporary_capacity = 0;
        CUDA_CHECK(hprlp_device_malloc_capacity(&w->temporary, static_cast<size_t>(rows) * sizeof(double)));
        w->temporary_capacity = rows;
    }
    double warm_norm = 0.0;
    if (w->warm) CUBLAS_CHECK(cublasDnrm2(w->blas, n, w->vector, 1, &warm_norm));
    const bool preserve = w->warm && std::isfinite(warm_norm) && warm_norm > 0.0;
    // Perturb warm starts so newly released rows/columns can contribute a direction.
    seed_sieved_lambda_vector<<<(n + 255) / 256, 256, 0, w->stream>>>(
        w->vector, n, preserve ? 1e-3 * warm_norm / std::sqrt(double(n)) : 1.0,
        preserve);
    CUDA_CHECK(cudaGetLastError());

    SievedLambdaBlock blocks[2];
    if (!blocks[0].prepare(w->sparse, base, w->vector, w->temporary, w->next) ||
        (delta && !blocks[1].prepare(w->sparse, *delta, w->vector, w->temporary, w->next))) {
        w->warm = false;
        CUDA_CHECK(cudaStreamSynchronize(w->stream));
        return result;
    }
    result.status = HPRLP_sieved_lambda_status::IterationLimit;
    for (int i = 0; i < max_iterations; ++i) {
        result.iterations = i + 1;
        double norm = 0.0;
        CUBLAS_CHECK(cublasDnrm2(w->blas, n, w->vector, 1, &norm));
        if (!std::isfinite(norm) || norm <= 0.0) {
            result.status = HPRLP_sieved_lambda_status::Invalid;
            break;
        }
        const double inverse = 1.0 / norm;
        CUBLAS_CHECK(cublasDscal(w->blas, n, &inverse, w->vector, 1));
        blocks[0].multiply(w->sparse, false);
        blocks[1].multiply(w->sparse, blocks[0].nonzero);
        double eigenvalue = 0.0;
        CUBLAS_CHECK(cublasDdot(w->blas, n, w->vector, 1, w->next, 1, &eigenvalue));
        if (!std::isfinite(eigenvalue) || eigenvalue <= 0.0) {
            result.status = HPRLP_sieved_lambda_status::Invalid;
            break;
        }
        if (std::isfinite(rejection_cutoff)) {
            // For normalized v, v^T M^T M v is a lower bound on lambda_max.
            // Leave a rounding margin; equality must still allow activation.
            const double margin = 64 * std::numeric_limits<double>::epsilon() *
                std::max(eigenvalue, rejection_cutoff);
            const double lower_bound = eigenvalue - margin;
            if (lower_bound > rejection_cutoff) {
                result.status = HPRLP_sieved_lambda_status::Rejected;
                result.rejection_lower_bound = lower_bound;
                break;
            }
        }
        // Require ||Av - lambda v||_2 < tolerance * min(1, lambda).
        const double negative = -eigenvalue;
        CUBLAS_CHECK(cublasDaxpy(w->blas, n, &negative, w->vector, 1, w->next, 1));
        double residual = 0.0;
        CUBLAS_CHECK(cublasDnrm2(w->blas, n, w->next, 1, &residual));
        if (!std::isfinite(residual)) {
            result.status = HPRLP_sieved_lambda_status::Invalid;
            break;
        }
        if (residual < tolerance * std::min(1.0, eigenvalue)) {
            result.status = HPRLP_sieved_lambda_status::Converged;
            result.value = eigenvalue;
            break;
        }
        CUBLAS_CHECK(cublasDaxpy(w->blas, n, &eigenvalue, w->vector, 1, w->next, 1));
        CUDA_CHECK(cudaMemcpyAsync(w->vector, w->next, static_cast<size_t>(n) * sizeof(double),
                                   cudaMemcpyDeviceToDevice, w->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(w->stream));
    w->warm = result.status != HPRLP_sieved_lambda_status::Invalid;
    return result;
}
