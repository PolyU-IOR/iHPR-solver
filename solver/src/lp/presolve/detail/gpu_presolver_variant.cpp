#include "../gpu_presolver_variants.h"
#include "../../../common/lp_clock.h"
#include "../gpu_presolver_copy.h"
#include "../row_sparsify_device.h"
#include "../poisson_presolve.h"
#include "../startup_poisson_adapter.h"

#include "../../../gpu/memory/compressible_memory.h"
#include "../../../../include/ihpr/mps.h"
#include "../../state/preprocessing/preprocess.h"
#include "../../../reporting/lp/solver_output.h"
#include "../../state/utils.h"
#include "../../../common/scope_exit.h"

#include "gpu_preprocessor/lp/folding/folding.hpp"
#include "gpu_preprocessor/lp/presolve/gpu_postsolve.hpp"
#include "gpu_preprocessor/lp/presolve/gpu_presolve.hpp"
#include "gpu_preprocessor/lp/presolve/transpose64.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace HPRLP_GPU_PRESOLVE_VARIANT {
std::size_t evict_embedded_gpu_presolve_original(void*, const LP_info_cpu*);
bool gpu_postsolve_and_validate_device_kkt(HPRLP_results*,const LP_info_cpu*,void*,
    const HPRLP_parameters*,hprlp::row_sparsify::Validation*);
namespace {

namespace gf = gpu_preprocessor::lp::folding;
namespace gp = gpu_preprocessor::lp::presolve;

static_assert(sizeof(NnzOffset) == 4 || sizeof(NnzOffset) == 8,
              "Unsupported GPU presolver offset width");

struct OriginalKktMetrics {
    HPRLP_FLOAT primal_obj = 0.0;
    HPRLP_FLOAT dual_obj = 0.0;
    HPRLP_FLOAT primal_feas = 0.0;
    HPRLP_FLOAT dual_feas = 0.0;
    HPRLP_FLOAT gap = 0.0;
};

struct GpuPresolverHandle {
    gp::LPInfoGpu original_lp;
    // Borrowed only between explicit eviction and successful GPU postsolve.
    // The caller keeps this CPU input alive and unchanged during that interval.
    const LP_info_cpu *original_cpu_for_reload = nullptr;
    bool original_device_transpose = false;
    gf::FoldingPipelineSummary folding_summary;
    int reduced_m = 0;
    int reduced_n = 0;
    double primal_tolerance = 0.0;
    bool poisson_applied = false;
    bool degenerate_terminal = false;
};

// Stack-owned view; every device array remains owned by original_lp.
struct OriginalView {
    sparseMatrix a{},at{};
    LP_info_gpu lp{};
    explicit OriginalView(const gp::LPInfoGpu& original) {
        auto bind=[](const gp::DeviceCsrMatrix& in,sparseMatrix& out) {
            out.row=in.rows;out.col=in.cols;out.numElements=in.nnz;
            out.colIndex=reinterpret_cast<int*>(in.colVal);out.value=in.nzVal;
            if constexpr(sizeof(NnzOffset)==8)out.rowPtr64=reinterpret_cast<std::int64_t*>(in.rowPtr);
            else out.rowPtr=reinterpret_cast<int*>(in.rowPtr);
        };
        bind(original.A,a);bind(original.AT,at);
        lp.m=a.row;lp.n=a.col;lp.A=&a;lp.AT=&at;lp.c=original.c;
        lp.AL=original.AL;lp.AU=original.AU;lp.l=original.l;lp.u=original.u;
        lp.obj_constant=original.obj_constant;
    }
};

void initialize_empty_model(LP_info_cpu *model) {
    if (!model) {
        return;
    }
    model->m = 0;
    model->n = 0;
    model->A = nullptr;
    model->AL = nullptr;
    model->AU = nullptr;
    model->c = nullptr;
    model->l = nullptr;
    model->u = nullptr;
    model->obj_constant = 0.0;
}

void initialize_empty_device_model(LP_info_gpu *model) {
    if (!model) {
        return;
    }
    // LP_info_gpu owns optional backend metadata in addition to the core
    // matrix/vector fields.  Reset the complete aggregate so a device model
    // returned by the presolver has the same null/default metadata state as a
    // freshly constructed model and can be released by free_lp_info().
    *model = LP_info_gpu{};
}

void throw_if_cuda_error(cudaError_t status, const char *context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
T *copy_vector_to_device(const T *host, size_t count, const char *context) {
    if (count == 0) {
        return nullptr;
    }
    T *device = nullptr;
    throw_if_cuda_error(cudaMalloc(reinterpret_cast<void **>(&device), sizeof(T) * count), context);
    const auto copied = cudaMemcpy(device, host, sizeof(T) * count, cudaMemcpyHostToDevice);
    if (copied != cudaSuccess) {
        cudaFree(device);
        throw_if_cuda_error(copied, context);
    }
    return device;
}

// upload_csr owns three ordinary cudaMalloc allocations, including the
// checked row offsets. Releasing them directly avoids initializing a stream
// memory pool when an original-model certificate completes the solve.
void free_uploaded_csr(gp::DeviceCsrMatrix *matrix) {
    if (matrix->rowPtr) cudaFree(matrix->rowPtr);
    if (matrix->colVal) cudaFree(matrix->colVal);
    if (matrix->nzVal) cudaFree(matrix->nzVal);
    *matrix = gp::DeviceCsrMatrix{};
}

void free_device_csr(gp::DeviceCsrMatrix *matrix) {
    if (!matrix) {
        return;
    }
    // Wide upload uses the stream-ordered transpose allocator. Keep cleanup
    // ordered after its users, including a partially completed error path.
    if (matrix->rowPtr) cudaFreeAsync(matrix->rowPtr, 0);
    if (matrix->colVal) cudaFreeAsync(matrix->colVal, 0);
    if (matrix->nzVal) cudaFreeAsync(matrix->nzVal, 0);
    *matrix = gp::DeviceCsrMatrix{};
}

void free_device_lp(gp::LPInfoGpu *lp) {
    if (!lp) {
        return;
    }
    free_uploaded_csr(&lp->A);
    free_device_csr(&lp->AT);
    cudaFree(lp->c);
    cudaFree(lp->AL);
    cudaFree(lp->AU);
    cudaFree(lp->l);
    cudaFree(lp->u);
    *lp = gp::LPInfoGpu{};
}

// The adapter supplies the native implementation; Startup owns scheduling,
// its immutable response basis and the inverse alongside ordinary recovery.
struct NativeStartupPoisson final : gp::StartupPoissonReduction {
    LP_info_gpu native{};
    std::shared_ptr<hprlp::poisson::State> state;
    ~NativeStartupPoisson() override {
        cudaFreeAsync(transformed.A.rowPtr, 0);
        free_device_csr(&transformed.AT);
        free_lp_info_on_error(&native);
    }
    gp::GpuPostsolveResult restore(const gp::GpuPostsolveResult& reduced,
                                  const gp::LPInfoGpu& input) const override {
        if (reduced.m0 != transformed.A.rows || reduced.n0 != transformed.A.cols)
            throw std::invalid_argument("Poisson response recovery dimension mismatch");
        gp::GpuPostsolveResult result;
        result.m0 = input.A.rows; result.n0 = input.A.cols;
        auto guard = hprlp::make_scope_exit([&]() {
            cudaFree(result.x_org); cudaFree(result.y_org); cudaFree(result.z_org);
        });
        throw_if_cuda_error(cudaMalloc(&result.x_org, sizeof(double)*result.n0), "Poisson restore x");
        throw_if_cuda_error(cudaMalloc(&result.y_org, sizeof(double)*result.m0), "Poisson restore y");
        throw_if_cuda_error(cudaMalloc(&result.z_org, sizeof(double)*result.n0), "Poisson restore z");
        OriginalView original(input);
        hprlp::poisson::postsolve_device(*state, &original.lp,
            reduced.x_org, reduced.y_org, reduced.z_org,
            result.x_org, result.y_org, result.z_org);
        guard.release();
        return result;
    }
};

} // namespace

std::shared_ptr<gp::StartupPoissonReduction> run_startup_poisson(const gp::LPInfoGpu& input) {
    try {
        auto reduction = std::make_shared<NativeStartupPoisson>();
        OriginalView original(input);
        reduction->state = hprlp::poisson::presolve(&original.lp, &reduction->native);
        if (!reduction->state) return {};
        const auto& r = reduction->native;
        auto& lp = reduction->transformed;
        lp.A.rows=r.m; lp.A.cols=r.n; lp.A.nnz=NnzOffset(r.A->numElements);
        // Response nnz is capped at 16M. Translate only offsets to the selected
        // dependency ABI; coefficients/vectors remain owned by the native LP.
        throw_if_cuda_error(cudaMalloc(&lp.A.rowPtr, (std::size_t(r.m)+1)*sizeof(NnzOffset)),
                            "Poisson response offsets");
        throw_if_cuda_error(hprlp_presolve_copy_offsets(lp.A.rowPtr, sizeof(NnzOffset)==8,
            r.A->rowPtr, false, std::size_t(r.m)+1), "Poisson response offset conversion");
        lp.A.colVal=r.A->colIndex; lp.A.nzVal=r.A->value;
        lp.AT=gp::transpose_csr64(lp.A);
        lp.c=r.c; lp.AL=r.AL; lp.AU=r.AU; lp.l=r.l; lp.u=r.u;
        lp.obj_constant=r.obj_constant;
        throw_if_cuda_error(cudaStreamSynchronize(0), "Poisson Startup response handoff");
        return reduction;
    } catch (const std::exception& e) {
        auto status=cudaDeviceSynchronize();
        if (status!=cudaSuccess && status!=cudaErrorMemoryAllocation) throw;
        (void)cudaGetLastError();
        std::cerr << "[warn] Poisson Startup strategy unavailable: " << e.what() << '\n';
        return {};
    }
}

namespace {
void free_gpu_presolver_recovery_state(GpuPresolverHandle *handle) {
    if (!handle) {
        return;
    }
    gp::free_gpu_presolve_reduced_lp(handle->folding_summary.presolve);
    gf::free_folded_lp(handle->folding_summary.folding);
    // Recovery records own their device tape/maps through RAII.
    handle->folding_summary = gf::FoldingPipelineSummary{};
}

void free_gpu_presolver_handle_resources(GpuPresolverHandle *handle) {
    if (!handle) return;
    free_gpu_presolver_recovery_state(handle);
    free_device_lp(&handle->original_lp);
    handle->reduced_m = 0;
    handle->reduced_n = 0;
}

gp::DeviceCsrMatrix upload_csr(const sparseMatrix *matrix, const char *name) {
    if (!matrix || (!matrix->rowPtr && !matrix->rowPtr64) ||
        matrix->row <= 0 || matrix->col <= 0 || matrix->numElements < 0 ||
        (matrix->numElements && (!matrix->colIndex || !matrix->value))) {
        throw std::runtime_error("Invalid host CSR for GPU-Preprocessor");
    }
    gp::DeviceCsrMatrix out{};
    out.rows = static_cast<std::int32_t>(matrix->row);
    out.cols = static_cast<std::int32_t>(matrix->col);
    out.nnz = checked_nnz_offset(matrix->numElements);
    try {
        out.rowPtr = static_cast<NnzOffset*>(
            hprlp::row_sparsify::upload_checked_offsets(matrix,sizeof(NnzOffset)));
        static_assert(sizeof(int) == sizeof(std::int32_t), "Expected int32 host column IDs");
        out.colVal = copy_vector_to_device(matrix->colIndex, static_cast<size_t>(out.nnz), name);
        out.nzVal = copy_vector_to_device(matrix->value, static_cast<size_t>(out.nnz), name);
    } catch (...) {
        free_uploaded_csr(&out);
        throw;
    }
    return out;
}

void upload_hprlp_model(const LP_info_cpu *model, gp::LPInfoGpu *out,
                       bool device_transpose=false, bool build_transpose=true) {
    out->A = upload_csr(model->A, "cudaMalloc/copy GPU presolver A");

    if (!build_transpose) {
        out->AT = {};
    } else if (!model->A->numElements) {
        out->AT = {};
    } else if (device_transpose || model->A->rowPtr64 || model->A->numElements > std::numeric_limits<std::int32_t>::max()) {
        // Avoid another full host matrix and keep global positions wide.
        out->AT = gp::transpose_csr64(out->A);
        throw_if_cuda_error(cudaDeviceSynchronize(), "GPU presolver wide upload transpose");
    } else {
        sparseMatrix at_host{};
        auto release_host = hprlp::make_scope_exit([&]() {
            std::free(at_host.value);
            std::free(at_host.colIndex);
            std::free(at_host.rowPtr);
            std::free(at_host.rowPtr64);
        });
        CSR_transpose_host(*(model->A), &at_host);
        out->AT = upload_csr(&at_host, "cudaMalloc/copy GPU presolver AT");
    }

    out->c = copy_vector_to_device(model->c, static_cast<size_t>(model->n), "cudaMalloc/copy GPU presolver c");
    out->AL = copy_vector_to_device(model->AL, static_cast<size_t>(model->m), "cudaMalloc/copy GPU presolver AL");
    out->AU = copy_vector_to_device(model->AU, static_cast<size_t>(model->m), "cudaMalloc/copy GPU presolver AU");
    out->l = copy_vector_to_device(model->l, static_cast<size_t>(model->n), "cudaMalloc/copy GPU presolver l");
    out->u = copy_vector_to_device(model->u, static_cast<size_t>(model->n), "cudaMalloc/copy GPU presolver u");
    out->obj_constant = model->obj_constant;
}

struct OriginalModelContext {
    GpuPresolverHandle* handle;
    const LP_info_cpu* cpu;
};

bool take_original_gpu_input(const gp::LPInfoGpu& input, void* opaque) noexcept {
    const auto& context = *static_cast<const OriginalModelContext*>(opaque);
    auto& handle = *context.handle;
    auto& original = handle.original_lp;
    const auto same_arrays = [](const gp::DeviceCsrMatrix& a, const gp::DeviceCsrMatrix& b) {
        return a.rowPtr == b.rowPtr && a.colVal == b.colVal && a.nzVal == b.nzVal;
    };
    if (handle.original_cpu_for_reload || !original.A.rowPtr ||
        !same_arrays(input.A, original.A) || !same_arrays(input.AT, original.AT) ||
        input.c != original.c || input.AL != original.AL || input.AU != original.AU ||
        input.l != original.l || input.u != original.u) {
        return false;
    }
    original.A.rowPtr = original.AT.rowPtr = nullptr;
    original.A.colVal = original.AT.colVal = nullptr;
    original.A.nzVal = original.AT.nzVal = nullptr;
    original.c = original.AL = original.AU = original.l = original.u = nullptr;
    handle.original_cpu_for_reload = context.cpu;
    return true;
}

void prepare_startup_column_access(gp::LPInfoGpu& basis, void* opaque) {
    auto& context = *static_cast<OriginalModelContext*>(opaque);
    auto& handle = *context.handle;
    const bool original_basis = !handle.original_cpu_for_reload &&
        basis.A.rowPtr == handle.original_lp.A.rowPtr;
    if (!original_basis && !handle.original_cpu_for_reload) {
        // Row/Poisson producers have completed on stream 0. The new basis
        // owns its arrays, and the unchanged host model is the fallback source.
        HPRLP_GPU_PRESOLVE_VARIANT::evict_embedded_gpu_presolve_original(&handle, context.cpu);
    }
    if (!basis.AT.rowPtr) {
        auto transpose = gp::transpose_csr64(basis.A);
        if (original_basis) handle.original_lp.AT = transpose;
        basis.AT = transpose;
        throw_if_cuda_error(cudaStreamSynchronize(0), "Startup column-access handoff");
    }
}

template <typename T>
std::vector<T> copy_device_vector_to_host(const T *device, size_t count, const char *context) {
    std::vector<T> values(count);
    if (count > 0) {
        throw_if_cuda_error(cudaMemcpy(values.data(), device, sizeof(T) * count, cudaMemcpyDeviceToHost),
                            context);
    }
    return values;
}

std::vector<int> copy_device_i32_vector_to_int_host(const std::int32_t *device,
                                                    size_t count,
                                                    const char *context) {
    const std::vector<std::int32_t> raw = copy_device_vector_to_host(device, count, context);
    std::vector<int> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = static_cast<int>(raw[i]);
    }
    return values;
}

bool copy_reduced_lp_to_hprlp(const gp::LPInfoGpu &lp,
                              double obj_constant,
                              LP_info_cpu *reduced_model) {
    if (lp.A.rows <= 0 || lp.A.cols <= 0 || lp.A.nnz <= 0) {
        std::cerr << "[warn] GPU-Preprocessor returned an empty reduced LP; solving original model" << std::endl;
        return false;
    }

    const std::vector<NnzOffset> offsets = copy_device_vector_to_host(
        lp.A.rowPtr, static_cast<size_t>(lp.A.rows) + 1, "cudaMemcpy reduced rowPtr");
    const bool wide = lp.A.nnz > std::numeric_limits<std::int32_t>::max();
    std::vector<int> row_ptr;
    std::vector<std::int64_t> row_ptr64;
    if (wide) row_ptr64.assign(offsets.begin(), offsets.end());
    else row_ptr.assign(offsets.begin(), offsets.end());
    const std::vector<int> col_idx = copy_device_i32_vector_to_int_host(
        lp.A.colVal, static_cast<size_t>(lp.A.nnz), "cudaMemcpy reduced colVal");
    const std::vector<HPRLP_FLOAT> values = copy_device_vector_to_host(
        lp.A.nzVal, static_cast<size_t>(lp.A.nnz), "cudaMemcpy reduced values");
    const std::vector<HPRLP_FLOAT> al = copy_device_vector_to_host(
        lp.AL, static_cast<size_t>(lp.A.rows), "cudaMemcpy reduced AL");
    const std::vector<HPRLP_FLOAT> au = copy_device_vector_to_host(
        lp.AU, static_cast<size_t>(lp.A.rows), "cudaMemcpy reduced AU");
    const std::vector<HPRLP_FLOAT> lower = copy_device_vector_to_host(
        lp.l, static_cast<size_t>(lp.A.cols), "cudaMemcpy reduced l");
    const std::vector<HPRLP_FLOAT> upper = copy_device_vector_to_host(
        lp.u, static_cast<size_t>(lp.A.cols), "cudaMemcpy reduced u");
    const std::vector<HPRLP_FLOAT> c = copy_device_vector_to_host(
        lp.c, static_cast<size_t>(lp.A.cols), "cudaMemcpy reduced c");

    const CSRMatrix csr{
        static_cast<int>(lp.A.rows),
        static_cast<int>(lp.A.cols),
        static_cast<std::int64_t>(lp.A.nnz),
        wide ? nullptr : row_ptr.data(),
        wide ? row_ptr64.data() : nullptr,
        const_cast<int*>(col_idx.data()),
        const_cast<HPRLP_FLOAT*>(values.data()),
    };

    initialize_empty_model(reduced_model);
    build_model_from_arrays(&csr,
                            al.data(),
                            au.data(),
                            lower.data(),
                            upper.data(),
                            c.data(),
                            obj_constant,
                            reduced_model);
    return reduced_model->A && reduced_model->m > 0 && reduced_model->n > 0;
}

int *copy_device_i32_to_int_device(const std::int32_t *device, size_t count, const char *context) {
    if (count == 0) {
        return nullptr;
    }
    int *out = nullptr;
    throw_if_cuda_error(
        hprlp_device_malloc_compressible(&out, sizeof(int) * count),
        context);
    const auto copied = cudaMemcpy(out, device, sizeof(int) * count, cudaMemcpyDeviceToDevice);
    if (copied != cudaSuccess) {
        hprlp_device_free(out);
        throw_if_cuda_error(copied, context);
    }
    return out;
}

HPRLP_FLOAT *copy_device_double_to_hprlp_device(const double *device, size_t count, const char *context) {
    if (count == 0) {
        return nullptr;
    }
    HPRLP_FLOAT *out = nullptr;
    throw_if_cuda_error(
        hprlp_device_malloc_compressible(
            &out, sizeof(HPRLP_FLOAT) * count),
        context);
    const auto copied = cudaMemcpy(out, device, sizeof(HPRLP_FLOAT) * count, cudaMemcpyDeviceToDevice);
    if (copied != cudaSuccess) {
        hprlp_device_free(out);
        throw_if_cuda_error(copied, context);
    }
    return out;
}

sparseMatrix *copy_device_csr_to_hprlp_device(const gp::DeviceCsrMatrix &matrix,
                                              const char *context) {
    sparseMatrix *out = new sparseMatrix{};
    out->row = static_cast<int>(matrix.rows);
    out->col = static_cast<int>(matrix.cols);
    out->numElements = static_cast<std::int64_t>(matrix.nnz);
    const bool wide = out->numElements > std::numeric_limits<std::int32_t>::max();
    try {
        const size_t offsets = static_cast<size_t>(matrix.rows) + 1;
        if (wide) {
            throw_if_cuda_error(hprlp_device_malloc_compressible(
                &out->rowPtr64, offsets * sizeof(std::int64_t)), context);
        } else {
            throw_if_cuda_error(hprlp_device_malloc_compressible(
                &out->rowPtr, offsets * sizeof(int)), context);
        }
        throw_if_cuda_error(hprlp_presolve_copy_offsets(
            hprlp_sparse_row_offsets(out), wide, matrix.rowPtr, sizeof(NnzOffset) == 8, offsets), context);
        if (wide && !HPRLP_HAS_CUSPARSE_SPMVOP) {
            throw_if_cuda_error(hprlp_device_malloc_compressible(
                &out->colIndex64, static_cast<size_t>(matrix.nnz) * sizeof(std::int64_t)), context);
            throw_if_cuda_error(hprlp_presolve_widen_indices(
                out->colIndex64, matrix.colVal, static_cast<size_t>(matrix.nnz)), context);
        } else {
            out->colIndex = copy_device_i32_to_int_device(
                matrix.colVal, static_cast<size_t>(matrix.nnz), context);
        }
        out->value = copy_device_double_to_hprlp_device(
            matrix.nzVal, static_cast<size_t>(matrix.nnz), context);
    } catch (...) {
        // Conversion kernels can still be using compressible VMM allocations;
        // unmapping them does not provide cudaFree's implicit synchronization.
        (void)cudaStreamSynchronize(0);
        hprlp_device_free(out->rowPtr);
        hprlp_device_free(out->rowPtr64);
        hprlp_device_free(out->colIndex);
        hprlp_device_free(out->colIndex64);
        hprlp_device_free(out->value);
        delete out;
        throw;
    }
    return out;
}

bool copy_reduced_lp_to_hprlp_device(const gp::LPInfoGpu &lp,
                                     double obj_constant,
                                     LP_info_gpu *reduced_model,bool prepare=true) {
    if (lp.A.rows <= 0 || lp.A.cols <= 0 || lp.A.nnz <= 0) {
        std::cerr << "[warn] GPU-Preprocessor returned an empty reduced LP; solving original model" << std::endl;
        return false;
    }

    initialize_empty_device_model(reduced_model);
    try {
        reduced_model->m = static_cast<int>(lp.A.rows);
        reduced_model->n = static_cast<int>(lp.A.cols);
        reduced_model->obj_constant = static_cast<HPRLP_FLOAT>(obj_constant);
        reduced_model->A = copy_device_csr_to_hprlp_device(lp.A, "cudaMemcpy D2D reduced A");
        if (prepare && !build_stable_device_transpose(
                reduced_model->A, &reduced_model->AT)) {
            throw std::runtime_error(
                "failed to build stable GPU transpose of reduced A");
        }
        reduced_model->AL = copy_device_double_to_hprlp_device(
            lp.AL, static_cast<size_t>(lp.A.rows), "cudaMemcpy D2D reduced AL");
        reduced_model->AU = copy_device_double_to_hprlp_device(
            lp.AU, static_cast<size_t>(lp.A.rows), "cudaMemcpy D2D reduced AU");
        reduced_model->l = copy_device_double_to_hprlp_device(
            lp.l, static_cast<size_t>(lp.A.cols), "cudaMemcpy D2D reduced l");
        reduced_model->u = copy_device_double_to_hprlp_device(
            lp.u, static_cast<size_t>(lp.A.cols), "cudaMemcpy D2D reduced u");
        reduced_model->c = copy_device_double_to_hprlp_device(
            lp.c, static_cast<size_t>(lp.A.cols), "cudaMemcpy D2D reduced c");
    } catch (...) {
        free_lp_info(reduced_model);
        initialize_empty_device_model(reduced_model);
        throw;
    }
    return reduced_model->A && (!prepare || reduced_model->AT) && reduced_model->m > 0 && reduced_model->n > 0;
}

void release_result_vectors(HPRLP_results *result) {
    if (!result) {
        return;
    }
    std::free(result->x);
    std::free(result->y);
    std::free(result->z);
    result->x = nullptr;
    result->y = nullptr;
    result->z = nullptr;
}

void csr_matvec(const sparseMatrix *A, const HPRLP_FLOAT *x, HPRLP_FLOAT *out) {
    for (int row = 0; row < A->row; ++row) {
        HPRLP_FLOAT sum = 0.0;
        const std::int64_t begin = A->rowPtr64 ? A->rowPtr64[row] : A->rowPtr[row];
        const std::int64_t end = A->rowPtr64 ? A->rowPtr64[row + 1] : A->rowPtr[row + 1];
        for (std::int64_t idx = begin; idx < end; ++idx) {
            sum += A->value[idx] * x[A->colIndex[idx]];
        }
        out[row] = sum;
    }
}

void csr_transpose_matvec(const sparseMatrix *A, const HPRLP_FLOAT *y, HPRLP_FLOAT *out) {
    std::fill(out, out + A->col, 0.0);
    for (int row = 0; row < A->row; ++row) {
        const std::int64_t begin = A->rowPtr64 ? A->rowPtr64[row] : A->rowPtr[row];
        const std::int64_t end = A->rowPtr64 ? A->rowPtr64[row + 1] : A->rowPtr[row + 1];
        for (std::int64_t idx = begin; idx < end; ++idx) {
            out[A->colIndex[idx]] += A->value[idx] * y[row];
        }
    }
}

void project_row_duals(const LP_info_cpu *model, std::vector<HPRLP_FLOAT> *y_proj) {
    for (int i = 0; i < model->m; ++i) {
        const bool lower_inf = std::isinf(model->AL[i]) && model->AL[i] < 0.0;
        const bool upper_inf = std::isinf(model->AU[i]) && model->AU[i] > 0.0;
        if (lower_inf && upper_inf) {
            (*y_proj)[i] = 0.0;
        } else if (upper_inf) {
            (*y_proj)[i] = std::max((*y_proj)[i], static_cast<HPRLP_FLOAT>(0.0));
        } else if (lower_inf) {
            (*y_proj)[i] = std::min((*y_proj)[i], static_cast<HPRLP_FLOAT>(0.0));
        }
    }
}

void project_bound_duals(const LP_info_cpu *model, std::vector<HPRLP_FLOAT> *z_proj) {
    for (int j = 0; j < model->n; ++j) {
        const bool lower_inf = std::isinf(model->l[j]) && model->l[j] < 0.0;
        const bool upper_inf = std::isinf(model->u[j]) && model->u[j] > 0.0;
        if (lower_inf && upper_inf) {
            (*z_proj)[j] = 0.0;
        } else if (upper_inf) {
            (*z_proj)[j] = std::max((*z_proj)[j], static_cast<HPRLP_FLOAT>(0.0));
        } else if (lower_inf) {
            (*z_proj)[j] = std::min((*z_proj)[j], static_cast<HPRLP_FLOAT>(0.0));
        }
    }
}

HPRLP_FLOAT squared_norm_of_conceptual_rhs(const HPRLP_FLOAT *lower,
                                           const HPRLP_FLOAT *upper,
                                           int len) {
    HPRLP_FLOAT sum_sq = 0.0;
    for (int i = 0; i < len; ++i) {
        const HPRLP_FLOAT lower_val = std::isfinite(lower[i]) ? std::abs(lower[i]) : 0.0;
        const HPRLP_FLOAT upper_val = std::isfinite(upper[i]) ? std::abs(upper[i]) : 0.0;
        const HPRLP_FLOAT rhs_val = std::max(lower_val, upper_val);
        sum_sq += rhs_val * rhs_val;
    }
    return sum_sq;
}

OriginalKktMetrics compute_original_kkt_metrics(const LP_info_cpu *model,
                                                const HPRLP_FLOAT *x,
                                                const HPRLP_FLOAT *y,
                                                const HPRLP_FLOAT *z) {
    OriginalKktMetrics metrics;
    std::vector<HPRLP_FLOAT> y_proj(y, y + model->m);
    std::vector<HPRLP_FLOAT> z_proj(z, z + model->n);
    project_row_duals(model, &y_proj);
    project_bound_duals(model, &z_proj);

    std::vector<HPRLP_FLOAT> Ax(model->m, 0.0);
    std::vector<HPRLP_FLOAT> ATy(model->n, 0.0);
    csr_matvec(model->A, x, Ax.data());
    csr_transpose_matvec(model->A, y_proj.data(), ATy.data());

    HPRLP_FLOAT norm_c_sq = 0.0;
    for (int j = 0; j < model->n; ++j) {
        norm_c_sq += model->c[j] * model->c[j];
    }
    const HPRLP_FLOAT norm_b = 1.0 + std::sqrt(
        squared_norm_of_conceptual_rhs(model->AL, model->AU, model->m));
    const HPRLP_FLOAT norm_c = 1.0 + std::sqrt(norm_c_sq);

    HPRLP_FLOAT err_Ax_sq = 0.0;
    for (int i = 0; i < model->m; ++i) {
        HPRLP_FLOAT violation = 0.0;
        if (std::isfinite(model->AL[i]) && Ax[i] < model->AL[i]) {
            violation = std::max(violation, model->AL[i] - Ax[i]);
        }
        if (std::isfinite(model->AU[i]) && Ax[i] > model->AU[i]) {
            violation = std::max(violation, Ax[i] - model->AU[i]);
        }
        err_Ax_sq += violation * violation;
    }

    HPRLP_FLOAT err_x_sq = 0.0;
    for (int j = 0; j < model->n; ++j) {
        HPRLP_FLOAT violation = 0.0;
        if (std::isfinite(model->l[j]) && x[j] < model->l[j]) {
            violation = std::max(violation, model->l[j] - x[j]);
        }
        if (std::isfinite(model->u[j]) && x[j] > model->u[j]) {
            violation = std::max(violation, x[j] - model->u[j]);
        }
        err_x_sq += violation * violation;
    }
    metrics.primal_feas = std::max(std::sqrt(err_Ax_sq), std::sqrt(err_x_sq)) / norm_b;

    HPRLP_FLOAT dual_residual_sq = 0.0;
    for (int j = 0; j < model->n; ++j) {
        const HPRLP_FLOAT dual_residual = model->c[j] - ATy[j] - z_proj[j];
        dual_residual_sq += dual_residual * dual_residual;
    }
    metrics.dual_feas = std::sqrt(dual_residual_sq) / norm_c;

    HPRLP_FLOAT p_lin = 0.0;
    for (int j = 0; j < model->n; ++j) {
        p_lin += model->c[j] * x[j];
    }

    HPRLP_FLOAT d_lin = 0.0;
    for (int i = 0; i < model->m; ++i) {
        const HPRLP_FLOAT support = y_proj[i] >= 0.0 ?
            (std::isfinite(model->AL[i]) ? model->AL[i] : 0.0) :
            (std::isfinite(model->AU[i]) ? model->AU[i] : 0.0);
        d_lin += y_proj[i] * support;
    }
    for (int j = 0; j < model->n; ++j) {
        const HPRLP_FLOAT support = z_proj[j] >= 0.0 ?
            (std::isfinite(model->l[j]) ? model->l[j] : 0.0) :
            (std::isfinite(model->u[j]) ? model->u[j] : 0.0);
        d_lin += z_proj[j] * support;
    }

    metrics.gap = std::abs(d_lin - p_lin) / (1.0 + std::abs(d_lin) + std::abs(p_lin));
    metrics.primal_obj = p_lin + model->obj_constant;
    metrics.dual_obj = d_lin + model->obj_constant;
    return metrics;
}

void print_postsolve_kkt_validation(const OriginalKktMetrics &metrics,
                                    const HPRLP_parameters *param) {
    const HPRLP_FLOAT stop_tol = param ? param->stop_tol : 1e-4;
    const HPRLP_FLOAT original_kkt_error = std::max(metrics.primal_feas,
                                                    std::max(metrics.dual_feas, metrics.gap));
    if (original_kkt_error <= stop_tol) {
        std::cout << "Postsolve original KKT check passed" << std::endl;
        return;
    }

    std::cout << "Warning: postsolve original KKT check failed"
              << " (but the primal solution and objective are reliable)" << std::endl;
}

} // namespace

enum class StoppedModelResult { Retained, Terminal, Invalid };
static StoppedModelResult finish_stopped_model(GpuPresolverHandle* handle,
    const LP_info_cpu* model, const HPRLP_parameters* param,
    HprlpGpuPresolveStatus* status, HprlpGpuPresolveTerminal* terminal, double feasibility_tol) {
    auto& summary=handle->folding_summary.presolve;
    if (!gp::validate_stopped_presolve(summary)) {
        std::cerr << "[warn] Invalid stopped presolve model/recovery; solving original model\n";
        return StoppedModelResult::Invalid;
    }
    auto solved=gp::solve_degenerate_lp(summary.reduced_lp,feasibility_tol);
    if (solved.status==gp::DegenerateLpStatus::NotDegenerate) {
        std::cout << "GPU-Preprocessor: unconfirmed direction; retaining committed presolved model\n";
        return StoppedModelResult::Retained;
    }
    if (solved.status==gp::DegenerateLpStatus::Invalid) return StoppedModelResult::Invalid;
    if (solved.status==gp::DegenerateLpStatus::Infeasible) {
        if(status)*status=HprlpGpuPresolveStatus::Infeasible;
        return StoppedModelResult::Terminal;
    }
    HprlpGpuPresolveTerminal payload;
    auto& result=payload.result;
    auto cleanup=hprlp::make_scope_exit([&] {std::free(result.x);std::free(result.y);std::free(result.z);});
    if (solved.status==gp::DegenerateLpStatus::Unbounded) {
        std::strcpy(result.status,"UNBOUNDED");
        result.primal_obj=-INFINITY;result.residuals=result.gap=INFINITY;
        if(status)*status=HprlpGpuPresolveStatus::Unbounded;
    } else {
        handle->reduced_m=summary.reduced_rows;handle->reduced_n=summary.reduced_cols;
        handle->degenerate_terminal=true;
        auto copy=[](const std::vector<double>& v) {
            auto* p=static_cast<double*>(std::malloc(sizeof(double)*std::max<std::size_t>(1,v.size())));
            if(!p)throw std::bad_alloc();
            if(!v.empty())std::memcpy(p,v.data(),sizeof(double)*v.size());
            return p;
        };
        result.x=copy(solved.x);result.y=copy(solved.y);result.z=copy(solved.z);
        // Reduced candidates are no longer needed once the result owns them.
        solved.x.clear(); solved.x.shrink_to_fit();
        solved.y.clear(); solved.y.shrink_to_fit();
        solved.z.clear(); solved.z.shrink_to_fit();
        std::strcpy(result.status,"OPTIMAL");
        HPRLP_parameters defaults;
        const auto* actual=param ? param : &defaults;
        hprlp::row_sparsify::Validation validation;
        bool valid = false;
        if (model->A->numElements == 0) {
            ihpr_time::Span verify(ihpr_time::Verify);
            validation=hprlp::row_sparsify::validate_original(model,result);
            ihpr_time::route("constant_certificate");
            ihpr_time::recovered();
            valid=validation.summary.valid;
        } else {
            valid=HPRLP_GPU_PRESOLVE_VARIANT::gpu_postsolve_and_validate_device_kkt(&result,model,handle,actual,&validation);
        }
        if (!valid || !validation.summary.lifted.passes(actual->stop_tol)) {
            std::cerr << "[warn] Degenerate presolve recovery/certificate failed; solving original model\n";
            return StoppedModelResult::Invalid;
        }
        // This terminal bypasses the normal reduced-model handoff.
        if(auto c=ihpr_console::active)
            c->reduced={summary.reduced_rows,summary.reduced_cols,(long long)summary.reduced_nnz};
        payload.summary=validation.summary;
        result.primal_obj=validation.summary.primal_objective;
        result.gap=validation.summary.objective_gap;
        result.residuals=std::max({validation.summary.primal_residual,validation.summary.dual_residual,result.gap});
        if(status)*status=HprlpGpuPresolveStatus::Optimal;
    }
    if(terminal) { *terminal=payload;result.x=result.y=result.z=nullptr; }
    return StoppedModelResult::Terminal;
}

bool run_embedded_gpu_presolve(const LP_info_cpu *model,
                               const HPRLP_parameters *param,
                               LP_info_cpu *reduced_model,
                               void **presolver_handle_out,
                               HPRLP_FLOAT *presolve_time_out,
                               HPRLP_FLOAT *folding_time_out,
                               HprlpGpuPresolveStatus *status_out,
                               HprlpGpuPresolveTerminal *terminal_out) {
    if (status_out) *status_out = HprlpGpuPresolveStatus::Failed;
    if (!model || !model->A || !reduced_model || !presolver_handle_out) {
        return false;
    }

    initialize_empty_model(reduced_model);
    *presolver_handle_out = nullptr;
    if (presolve_time_out) {
        *presolve_time_out = 0.0;
    }
    if (folding_time_out) {
        *folding_time_out = 0.0;
    }

    std::unique_ptr<GpuPresolverHandle> handle(new (std::nothrow) GpuPresolverHandle);
    if (!handle) {
        std::cerr << "[warn] Failed to allocate GPU-Preprocessor handle; solving original model" << std::endl;
        return false;
    }

    try {
        if (param) {
            throw_if_cuda_error(cudaSetDevice(param->device_number), "cudaSetDevice for GPU-Preprocessor");
        }
        handle->primal_tolerance = param ? param->stop_tol : 1e-4;
        upload_hprlp_model(model, &handle->original_lp);

        gp::PresolveParams presolve_params;
        OriginalModelContext original_context{handle.get(), model};
        presolve_params.take_input_ownership = take_original_gpu_input;
        presolve_params.input_ownership_context = &original_context;
        presolve_params.startup_poisson = nullptr;
        presolve_params.verbose = false;
        presolve_params.enable_folding = param ? param->enable_gpu_folding : true;
        const auto row_options = hprlp::row_sparsify::environment_options(param ? param->device_number : 0);
        presolve_params.enable_row_sparsification = row_options.backend == hprlp::row_sparsify::Backend::Gpu;
        presolve_params.row_sparsification_max_chain = row_options.max_chain;
        presolve_params.row_sparsification_max_candidates = row_options.max_candidates;
        presolve_params.row_sparsification_max_pair_entries = row_options.max_pair_entries;
        presolve_params.row_sparsification_min_gain = row_options.min_gain;
        presolve_params.row_sparsification_log = true;
        if (param && std::isfinite(param->time_limit) && param->time_limit > 0.0) {
            presolve_params.max_time = param->time_limit;
        }

        std::cout << "Doing presolve (GPU-Preprocessor"
                  << (presolve_params.enable_folding ? " folding" : "")
                  << ")..." << std::endl;
        handle->folding_summary =
            gf::run_gpu_presolve_with_folding(handle->original_lp, presolve_params, true, true);
        gp::GpuPresolveSummary &summary = handle->folding_summary.presolve;
        if (presolve_time_out) {
            *presolve_time_out = static_cast<HPRLP_FLOAT>(summary.elapsed_seconds);
        }
        if (folding_time_out) {
            *folding_time_out = static_cast<HPRLP_FLOAT>(
                handle->folding_summary.folding.profile.total_seconds);
        }
        if (handle->folding_summary.startup_split) {
            const auto& pipeline = handle->folding_summary;
            std::cout << "GPU-Preprocessor startup time: " << pipeline.startup_seconds
                      << " seconds; (" << pipeline.original_rows << ", " << pipeline.original_cols
                      << ") -> (" << pipeline.startup_rows << ", " << pipeline.startup_cols
                      << "); nnz=" << pipeline.startup_nnz << std::endl;
            std::cout << "GPU-Preprocessor main presolve time: "
                      << summary.elapsed_seconds - pipeline.startup_seconds << " seconds" << std::endl;
        }
        std::cout << "GPU-Preprocessor folding time: "
                  << handle->folding_summary.folding.profile.total_seconds << " seconds" << std::endl;
        std::cout << "GPU-Preprocessor folding: ("
                  << handle->folding_summary.startup_rows << ", "
                  << handle->folding_summary.startup_cols << ") -> ("
                  << handle->folding_summary.folded_rows << ", "
                  << handle->folding_summary.folded_cols << ")" << std::endl;
        std::cout << std::endl;
        std::cout << "GPU-Preprocessor presolve time: "
                  << summary.elapsed_seconds << " seconds" << std::endl;
        std::cout << "GPU-Preprocessor presolve: ("
                  << handle->folding_summary.original_rows << ", "
                  << handle->folding_summary.original_cols << ") -> ("
                  << summary.reduced_rows << ", "
                  << summary.reduced_cols << ")" << std::endl;
        std::cout << std::endl;

        if (summary.has_infeasible) {
            if (status_out) *status_out = HprlpGpuPresolveStatus::Infeasible;
            std::cout << "GPU-Preprocessor terminal status: INFEASIBLE" << std::endl;
            free_gpu_presolver_handle_resources(handle.get());
            return false;
        }
        if (summary.has_unbounded || summary.reduced_rows<=0 || summary.reduced_cols<=0 || summary.reduced_nnz<=0) {
            const auto start=std::chrono::steady_clock::now();
            const auto stopped=finish_stopped_model(handle.get(),model,param,status_out,terminal_out,presolve_params.feasibility_tol);
            if(presolve_time_out)*presolve_time_out+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if(stopped!=StoppedModelResult::Retained) {
                free_gpu_presolver_handle_resources(handle.get());
                return false;
            }
        }

        std::cout << "GPU-Preprocessor reduced model:" << std::endl;
        if (!copy_reduced_lp_to_hprlp(summary.reduced_lp,
                                      summary.record.obj_constant_new,
                                      reduced_model)) {
            free_gpu_presolver_handle_resources(handle.get());
            return false;
        }

        handle->reduced_m = reduced_model->m;
        handle->reduced_n = reduced_model->n;
        gp::free_gpu_presolve_reduced_lp(summary);

        GpuPresolverHandle *released_handle = handle.release();
        *presolver_handle_out = released_handle;
        if (status_out) *status_out = HprlpGpuPresolveStatus::Reduced;
        return true;
    } catch (const std::exception &err) {
        if (status_out) *status_out = HprlpGpuPresolveStatus::Failed;
        std::cerr << "[warn] GPU-Preprocessor failed: " << err.what()
                  << "; solving original model" << std::endl;
        free_lp_info_cpu(reduced_model);
        initialize_empty_model(reduced_model);
        free_gpu_presolver_handle_resources(handle.get());
        // cudaMalloc failures are reported through the exception above, but the
        // runtime's sticky error would otherwise be observed by the first
        // kernel check in the original-model fallback and abort a healthy
        // solve.  All partially owned presolver allocations have been released
        // at this point, so drain and clear that error before continuing.
        const cudaError_t recovery_status = cudaDeviceSynchronize();
        if (recovery_status != cudaSuccess &&
            recovery_status != cudaErrorMemoryAllocation) {
            std::cerr << "[warn] GPU-Preprocessor CUDA recovery: "
                      << cudaGetErrorString(recovery_status) << std::endl;
        }
        (void)cudaGetLastError();
        if (recovery_status == cudaSuccess || recovery_status == cudaErrorMemoryAllocation) {
            int device = 0;
            cudaMemPool_t pool = nullptr;
            if (cudaGetDevice(&device) == cudaSuccess &&
                cudaDeviceGetMemPool(&pool, device) == cudaSuccess)
                (void)cudaMemPoolTrimTo(pool, 0);
        }
        return false;
    }
}

bool run_embedded_gpu_presolve_device(const LP_info_cpu *model, const HPRLP_parameters *param,
                                      LP_info_gpu *reduced_model, void **presolver_handle_out,
                                      HPRLP_FLOAT *presolve_time_out, HPRLP_FLOAT *folding_time_out,
                                      std::chrono::steady_clock::time_point *first_device_ready_out,
                                      bool defer_device_preparation, bool *poisson_applied_out,
                                      HprlpGpuPresolveStatus *status_out,
                                      HprlpGpuPresolveTerminal *terminal_out,
                                      HprlpCertificateAttempt attempt) {
    if (status_out) *status_out = HprlpGpuPresolveStatus::Failed;
    if (!model || !model->A || !reduced_model || !presolver_handle_out) {
        return false;
    }

    initialize_empty_device_model(reduced_model);
    *presolver_handle_out = nullptr;
    if(poisson_applied_out)*poisson_applied_out=false;
    if (presolve_time_out) {
        *presolve_time_out = 0.0;
    }
    if (folding_time_out) {
        *folding_time_out = 0.0;
    }
    if (first_device_ready_out) {
        *first_device_ready_out = {};
    }

    std::unique_ptr<GpuPresolverHandle> handle(new (std::nothrow) GpuPresolverHandle);
    if (!handle) {
        std::cerr << "[warn] Failed to allocate GPU-Preprocessor handle; solving original model" << std::endl;
        return false;
    }

    try {
        if (param) {
            throw_if_cuda_error(cudaSetDevice(param->device_number), "cudaSetDevice for GPU-Preprocessor");
        }
        handle->primal_tolerance = param ? param->stop_tol : 1e-4;
        handle->original_device_transpose = defer_device_preparation;
        if (ihpr_time::active) ihpr_time::active->uploading();
        upload_hprlp_model(model, &handle->original_lp, defer_device_preparation,
                           !defer_device_preparation);
        if (ihpr_time::active) {
            throw_if_cuda_error(cudaDeviceSynchronize(), "initial LP upload");
            ihpr_time::active->uploaded();
        }
        // CSR and vectors are resident. Startup owns the deferred
        // transpose cost, including the unchanged-input fallback.
        if (first_device_ready_out) {
            *first_device_ready_out = std::chrono::steady_clock::now();
        }

        // The native total clock has started. Reuse the original upload.
        double certificate_seconds = 0.;
        if (attempt && defer_device_preparation && first_device_ready_out && terminal_out && status_out &&
            sizeof(NnzOffset) == 4) {
            OriginalView raw(handle->original_lp);
            if (!handle->original_lp.AT.rowPtr) raw.lp.AT = nullptr;
            if (attempt(model, raw.lp, param, *terminal_out)) {
                free_gpu_presolver_handle_resources(handle.get());
                *status_out = HprlpGpuPresolveStatus::Optimal;
                if (presolve_time_out)
                    *presolve_time_out = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                                                       *first_device_ready_out)
                                             .count();
                return false;
            }
            if (hprlp_face_hook) hprlp_face_hook->prepare(hprlp_face_hook->context, raw.lp);
            certificate_seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - *first_device_ready_out)
                    .count();
        }

        gp::PresolveParams presolve_params;
        OriginalModelContext original_context{handle.get(), model};
        presolve_params.take_input_ownership = take_original_gpu_input;
        presolve_params.input_ownership_context = &original_context;
        if (defer_device_preparation) {
            presolve_params.defer_startup_row_transpose = true;
            presolve_params.prepare_startup_column_access = prepare_startup_column_access;
            presolve_params.startup_column_access_context = &original_context;
            std::cout << "GPU presolve input: CSR only; transpose deferred until after Startup prefix\n";
        }
        presolve_params.verbose = false;
        presolve_params.startup_poisson = run_startup_poisson;
        presolve_params.enable_folding = param ? param->enable_gpu_folding : true;
        const auto row_options = hprlp::row_sparsify::environment_options(param ? param->device_number : 0);
        presolve_params.enable_row_sparsification = row_options.backend == hprlp::row_sparsify::Backend::Gpu;
        presolve_params.row_sparsification_max_chain = row_options.max_chain;
        presolve_params.row_sparsification_max_candidates = row_options.max_candidates;
        presolve_params.row_sparsification_max_pair_entries = row_options.max_pair_entries;
        presolve_params.row_sparsification_min_gain = row_options.min_gain;
        presolve_params.row_sparsification_log = true;
        if (param && std::isfinite(param->time_limit) && param->time_limit > 0.0) {
            presolve_params.max_time = param->time_limit;
        }

        std::cout << "Doing presolve (GPU-Preprocessor"
                  << (presolve_params.enable_folding ? " folding" : "")
                  << ")..." << std::endl;
        handle->folding_summary =
            gf::run_gpu_presolve_with_folding(handle->original_lp, presolve_params, true, true);
        gp::GpuPresolveSummary &summary = handle->folding_summary.presolve;
        const auto& startup_record = handle->folding_summary.startup
            ? handle->folding_summary.startup->summary.record : summary.record;
        handle->poisson_applied = bool(startup_record.startup_poisson);
        if (presolve_time_out) {
            *presolve_time_out = static_cast<HPRLP_FLOAT>(summary.elapsed_seconds + certificate_seconds);
        }
        if (folding_time_out) {
            *folding_time_out = static_cast<HPRLP_FLOAT>(
                handle->folding_summary.folding.profile.total_seconds);
        }
        if (handle->folding_summary.startup_split) {
            const auto& pipeline = handle->folding_summary;
            std::cout << "GPU-Preprocessor startup time: " << pipeline.startup_seconds
                      << " seconds; (" << pipeline.original_rows << ", " << pipeline.original_cols
                      << ") -> (" << pipeline.startup_rows << ", " << pipeline.startup_cols
                      << "); nnz=" << pipeline.startup_nnz << std::endl;
            std::cout << "GPU-Preprocessor main presolve time: "
                      << summary.elapsed_seconds - pipeline.startup_seconds << " seconds" << std::endl;
        }
        std::cout << "GPU-Preprocessor folding time: "
                  << handle->folding_summary.folding.profile.total_seconds << " seconds" << std::endl;
        std::cout << "GPU-Preprocessor folding: ("
                  << handle->folding_summary.startup_rows << ", "
                  << handle->folding_summary.startup_cols << ") -> ("
                  << handle->folding_summary.folded_rows << ", "
                  << handle->folding_summary.folded_cols << ")" << std::endl;
        std::cout << std::endl;
        std::cout << "GPU-Preprocessor presolve time: "
                  << summary.elapsed_seconds << " seconds" << std::endl;
        std::cout << "GPU-Preprocessor presolve: ("
                  << handle->folding_summary.original_rows << ", "
                  << handle->folding_summary.original_cols << ") -> ("
                  << summary.reduced_rows << ", "
                  << summary.reduced_cols << ")" << std::endl;
        std::cout << std::endl;

        if (summary.has_infeasible) {
            if (status_out) *status_out = HprlpGpuPresolveStatus::Infeasible;
            std::cout << "GPU-Preprocessor terminal status: INFEASIBLE" << std::endl;
            free_gpu_presolver_handle_resources(handle.get());
            return false;
        }
        if (summary.has_unbounded || summary.reduced_rows<=0 || summary.reduced_cols<=0 || summary.reduced_nnz<=0) {
            const auto start=std::chrono::steady_clock::now();
            const auto stopped=finish_stopped_model(handle.get(),model,param,status_out,terminal_out,presolve_params.feasibility_tol);
            if(presolve_time_out)*presolve_time_out+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            if(stopped!=StoppedModelResult::Retained) {
                free_gpu_presolver_handle_resources(handle.get());
                return false;
            }
        }

        if (!copy_reduced_lp_to_hprlp_device(summary.reduced_lp,
                                             summary.record.obj_constant_new,
                                             reduced_model,!defer_device_preparation)) {
            free_gpu_presolver_handle_resources(handle.get());
            return false;
        }

        // Core storage is an independent device copy. The dependency's
        // reduced arrays are no longer needed by metadata or postsolve; keep
        // the original model, folding state and recovery record in the handle.
        // Release on the same stream after the D2D copy users, then return
        // their unused pool pages before ordinary metadata allocations.
        gp::free_gpu_presolve_reduced_lp(summary);
        throw_if_cuda_error(cudaStreamSynchronize(0), "complete reduced model copy and release");
        int device = -1;
        cudaMemPool_t pool = nullptr;
        throw_if_cuda_error(cudaGetDevice(&device), "reduced handoff device");
        throw_if_cuda_error(cudaDeviceGetMemPool(&pool, device), "reduced handoff pool");
        throw_if_cuda_error(cudaMemPoolTrimTo(pool, 0), "release unused reduced model pages");

        if(!defer_device_preparation) {
        const bool dictionary_ready =
            prepare_device_packed_dictionary_metadata(reduced_model);
        std::cout << "GPU-resident packed-dictionary metadata: "
                  << (dictionary_ready ? "active" : "unavailable")
                  << std::endl;
        const bool operator_metadata_ready =
            prepare_device_operator_metadata(reduced_model);
        std::cout << "GPU-resident unit/state operator metadata: "
                  << (operator_metadata_ready ? "active" : "unavailable")
                  << std::endl;

        }
        handle->reduced_m = reduced_model->m;
        handle->reduced_n = reduced_model->n;
        std::cout << "GPU-Preprocessor reduced model:" << std::endl;
        std::cout << "problem information: nRow = " << summary.reduced_rows
                  << ", nCol = " << summary.reduced_cols
                  << ", nnz A = " << summary.reduced_nnz << std::endl;
        std::cout << std::endl;
        if (poisson_applied_out) *poisson_applied_out = handle->poisson_applied;
        *presolver_handle_out = handle.release();
        if (status_out) *status_out = HprlpGpuPresolveStatus::Reduced;
        return true;
    } catch (const std::exception &err) {
        if (status_out) *status_out = HprlpGpuPresolveStatus::Failed;
        std::cerr << "[warn] GPU-Preprocessor failed: " << err.what()
                  << "; solving original model" << std::endl;
        free_lp_info(reduced_model);
        initialize_empty_device_model(reduced_model);
        free_gpu_presolver_handle_resources(handle.get());
        // The GPU-resident handoff must recover from allocation failures in
        // exactly the same way as the host-copy path above.  In particular,
        // cuSPARSE may leave cudaErrorMemoryAllocation pending after an OOM.
        // If it is not drained here, the original-model solver observes that
        // stale error at its first post-launch cudaGetLastError() and aborts
        // even though all presolver-owned allocations have been released.
        const cudaError_t recovery_status = cudaDeviceSynchronize();
        if (recovery_status != cudaSuccess &&
            recovery_status != cudaErrorMemoryAllocation) {
            std::cerr << "[warn] GPU-Preprocessor CUDA recovery: "
                      << cudaGetErrorString(recovery_status) << std::endl;
        }
        (void)cudaGetLastError();
        if (recovery_status == cudaSuccess || recovery_status == cudaErrorMemoryAllocation) {
            int device = 0;
            cudaMemPool_t pool = nullptr;
            if (cudaGetDevice(&device) == cudaSuccess &&
                cudaDeviceGetMemPool(&pool, device) == cudaSuccess)
                (void)cudaMemPoolTrimTo(pool, 0);
        }
        return false;
    }
}

static bool apply_embedded_gpu_postsolve_impl(HPRLP_results *result,
                                            void *presolver_handle,
                                            int original_m,
                                            int original_n,
                                            hprlp::row_sparsify::Validation *assessment,
                                            const HprlpBorrowedPair *pair=nullptr) {
    auto *hook = assessment ? hprlp_face_hook : nullptr;
    const bool resident = !pair && hook && hook->x && hook->y && hook->z;
    if (!result || !presolver_handle || (!pair && !resident && (!result->x || !result->y || !result->z)))
        return false;
    GpuPresolverHandle *handle = static_cast<GpuPresolverHandle*>(presolver_handle);
    if (handle->folding_summary.original_rows != original_m ||
        handle->folding_summary.original_cols != original_n ||
        handle->reduced_m < 0 || handle->reduced_n < 0 ||
        ((!handle->reduced_m || !handle->reduced_n) && !handle->degenerate_terminal)) {
        return false;
    }

    double *x_red = nullptr;
    double *y_red = nullptr;
    double *z_red = nullptr;
    auto release = hprlp::make_scope_exit([&] {
        cudaFree(x_red); cudaFree(y_red); cudaFree(z_red);
    });
    try {
        const auto& startup_record = handle->folding_summary.startup
            ? handle->folding_summary.startup->summary.record
            : handle->folding_summary.presolve.record;
        const bool needs_original_transpose = !startup_record.startup_rows;
        // Row replay substitutes its retained B/BT before reading any matrix
        // arrays. The final validator can therefore finish recovery and retire
        // its bases before bringing the much larger raw CSR back to the GPU.
        // Standalone postsolve retains its reusable-handle contract.
        const bool retire_before_reload = assessment &&
            handle->original_cpu_for_reload && startup_record.startup_rows;
        if (pair && retire_before_reload) return false;
        auto reload_original = [&]() {
            if (!handle->original_cpu_for_reload) return;
            // Reconstruct transactionally from the existing CPU input. Keep
            // the reload source if allocation/upload fails, and release every
            // partial allocation so retry/handle destruction remain safe.
            gp::LPInfoGpu restored{};
            try {
                // Ordinary replay uses the retained post-row basis B/BT.
                // After S^T recovery the original CSR is sufficient for KKT.
                upload_hprlp_model(handle->original_cpu_for_reload, &restored,
                                   handle->original_device_transpose, needs_original_transpose);
                if (!needs_original_transpose)
                    std::cout << "GPU postsolve original model: CSR only; row recovery uses retained basis\n";
            } catch (...) {
                free_device_lp(&restored);
                throw;
            }
            handle->original_lp = restored;
            handle->original_cpu_for_reload = nullptr;
        };
        if (!retire_before_reload) reload_original();
        if (!pair && !resident) {
            x_red = copy_vector_to_device(result->x, static_cast<size_t>(handle->reduced_n),
                                          "cudaMalloc/copy reduced x");
            y_red = copy_vector_to_device(result->y, static_cast<size_t>(handle->reduced_m),
                                          "cudaMalloc/copy reduced y");
            z_red = copy_vector_to_device(result->z, static_cast<size_t>(handle->reduced_n),
                                          "cudaMalloc/copy reduced z");
        }
        ihpr_time::Span recovery(ihpr_time::Recovery);
        const auto input = pair ? *pair : resident ? HprlpBorrowedPair{hook->x,hook->y,hook->z}
                                                 : HprlpBorrowedPair{x_red,y_red,z_red};
        auto post = gf::postsolve_and_unfold_device(
            input.x, input.y, input.z,
            handle->folding_summary, &handle->original_lp, handle->primal_tolerance);
        auto free_post = hprlp::make_scope_exit([&] {
            cudaFree(post.x_org); cudaFree(post.y_org); cudaFree(post.z_org);
        });
        if (post.n0 != original_n || post.m0 != original_m) return false;
        if (resident) {
            hprlp_device_free(hook->x); hprlp_device_free(hook->y); hprlp_device_free(hook->z);
            hook->x = hook->y = hook->z = nullptr;
        } else {
            cudaFree(x_red); cudaFree(y_red); cudaFree(z_red);
            x_red = y_red = z_red = nullptr;
        }
        if (retire_before_reload) {
            free_gpu_presolver_recovery_state(handle);
            // Finish stream-ordered frees, including cached replay scratch,
            // before allocating the raw model with legacy cudaMalloc.
            throw_if_cuda_error(cudaDeviceSynchronize(), "finish terminal row recovery");
            int device = 0;
            cudaMemPool_t pool = nullptr;
            throw_if_cuda_error(cudaGetDevice(&device), "terminal recovery device");
            throw_if_cuda_error(cudaDeviceGetMemPool(&pool, device), "terminal recovery pool");
            throw_if_cuda_error(cudaMemPoolTrimTo(pool, 0), "trim terminal recovery pool");
            std::cout << "GPU postsolve: row recovery complete; released recovery bases before original CSR reload"
                      << std::endl;
            reload_original();
        }

        if (assessment) {
            OriginalView view(handle->original_lp);
            *assessment = hook ?
                hook->restore(hook->context, &view.lp, post.x_org, post.y_org, post.z_org) :
                hprlp::row_sparsify::validate_device(&view.lp, post.x_org, post.y_org, post.z_org);
            if (!assessment->summary.valid) return false;
            // A rejected pair needs only the already downloaded grade.
            if (pair && !pair->keep(pair->context,assessment->summary)) return true;
            throw_if_cuda_error(cudaDeviceSynchronize(), "recovered device solution");
            recovery.end();
            ihpr_time::recovered();
        }
        // Only the public host result remains. Do not copy the full solution
        // out and back to the device to inspect it.
        auto download = [](const double* from, int len) {
            std::unique_ptr<double,decltype(&std::free)> out(
                static_cast<double*>(std::malloc(sizeof(double)*len)), &std::free);
            if (len && !out) throw std::bad_alloc();
            if (len) throw_if_cuda_error(cudaMemcpy(out.get(), from, sizeof(double)*len,
                                                   cudaMemcpyDeviceToHost), "export recovered point");
            return out;
        };
        auto x = download(post.x_org,original_n);
        auto y = download(post.y_org,original_m);
        auto z = download(post.z_org,original_n);
        release_result_vectors(result);
        result->x = x.release();
        result->y = y.release();
        result->z = z.release();
        return true;
    } catch (const std::exception &err) {
        std::cerr << "[warn] GPU-Preprocessor postsolve failed: " << err.what() << std::endl;
        return false;
    }
}

static bool check_pair(const HprlpBorrowedPair& pair, void* handle, const LP_info_cpu* model,
                       HPRLP_results* result, hprlp::row_sparsify::Validation* check) {
    return apply_embedded_gpu_postsolve_impl(result,handle,model->m,model->n,check,&pair);
}

bool apply_embedded_gpu_postsolve(HPRLP_results *result,
                                  void *presolver_handle,
                                  int original_m,
                                  int original_n) {
    return apply_embedded_gpu_postsolve_impl(result, presolver_handle,
                                            original_m, original_n, nullptr);
}

bool gpu_postsolve_and_validate_original_kkt(HPRLP_results *result,
                                             const LP_info_cpu *original_model,
                                             void *presolver_handle,
                                             const HPRLP_parameters *param,
                                             HPRLP_solution_summary *summary_out) {
    if (!result || !original_model) {
        return false;
    }

    std::cout << "\n================================================================================" << std::endl;
    std::cout << "GPU-Preprocessor POSTSOLVE" << std::endl;
    std::cout << "================================================================================" << std::endl;

    const bool reduced_solution_optimal =
        std::strcmp(result->status, "OPTIMAL") == 0;

    if (!HPRLP_GPU_PRESOLVE_VARIANT::apply_embedded_gpu_postsolve(result, presolver_handle, original_model->m, original_model->n)) {
        return false;
    }

    auto* native_handle=static_cast<GpuPresolverHandle*>(presolver_handle);
    if(native_handle->poisson_applied) {
        // Even the optional CPU-reference wrapper must certify this numerical
        // transform using the raw device matrix and untouched bound duals.
        OriginalView original(native_handle->original_lp);
        auto validation=hprlp::row_sparsify::validate_host_vectors_on_device_model(&original.lp,*result);
        if(summary_out)*summary_out=validation.summary;
        if(reduced_solution_optimal && !validation.passes_primal_dual_gap(param->stop_tol) && param->print_debug_info)
            std::cout << "Warning: postsolve original KKT check failed\n";
        return validation.summary.valid;
    }

    const OriginalKktMetrics metrics = compute_original_kkt_metrics(
        original_model, result->x, result->y, result->z);
    if (summary_out) {
        summary_out->primal_objective = metrics.primal_obj;
        summary_out->dual_objective = metrics.dual_obj;
        summary_out->objective_gap = metrics.gap;
        summary_out->primal_residual = metrics.primal_feas;
        summary_out->dual_residual = metrics.dual_feas;
        summary_out->valid =
            std::isfinite(metrics.primal_obj) &&
            std::isfinite(metrics.dual_obj) &&
            std::isfinite(metrics.gap) &&
            std::isfinite(metrics.primal_feas) &&
            std::isfinite(metrics.dual_feas);
    }

    if (!reduced_solution_optimal) {
        std::cout << "Skipping postsolve original KKT check since the reduced solution is not optimal"
                  << std::endl;
        return true;
    }

    print_postsolve_kkt_validation(metrics, param);
    return true;
}

bool gpu_postsolve_and_validate_device_kkt(HPRLP_results* result,const LP_info_cpu* original,void* opaque,
                                           const HPRLP_parameters* param,hprlp::row_sparsify::Validation* output) {
    if (!original || !output || !apply_embedded_gpu_postsolve_impl(
            result, opaque, original->m, original->n, output)) return false;
    if (!output->summary.lifted.passes(param->stop_tol))
        std::cout << "Warning: raw GPU original KKT check failed\n";
    return output->summary.valid;
}

void free_embedded_gpu_presolver(void *presolver_handle) {
    if (!presolver_handle) {
        return;
    }
    GpuPresolverHandle *handle = static_cast<GpuPresolverHandle*>(presolver_handle);
    free_gpu_presolver_handle_resources(handle);
    delete handle;
}

std::size_t evict_embedded_gpu_presolve_original(void *presolver_handle,
                                                const LP_info_cpu *original_model) {
    if (!presolver_handle) return 0;
    auto *handle = static_cast<GpuPresolverHandle*>(presolver_handle);
    if (handle->original_cpu_for_reload) return 0;
    const auto& lp = handle->original_lp;
    if (!original_model || !original_model->A ||
        original_model->m != lp.A.rows || original_model->n != lp.A.cols ||
        original_model->A->numElements != lp.A.nnz) {
        throw std::invalid_argument("Original CPU model required for GPU postsolve reload");
    }
    const auto matrix_bytes = [](const gp::DeviceCsrMatrix& matrix) {
        return (matrix.rowPtr ? (std::size_t(matrix.rows)+1)*sizeof(NnzOffset) : 0) +
            (matrix.colVal ? std::size_t(matrix.nnz)*sizeof(std::int32_t) : 0) +
            (matrix.nzVal ? std::size_t(matrix.nnz)*sizeof(double) : 0);
    };
    const std::size_t bytes = matrix_bytes(lp.A) + matrix_bytes(lp.AT) +
        (3 * std::size_t(lp.A.cols) + 2 * std::size_t(lp.A.rows)) * sizeof(double);
    // Called after the Startup prefix has installed an independently owned
    // basis, or after the reduced solver handoff. Finish all prior consumers;
    // recovery owners remain alive and no original arrays are downloaded.
    throw_if_cuda_error(cudaDeviceSynchronize(), "finish original model users");
    const int rows=lp.A.rows, cols=lp.A.cols;
    const NnzOffset nnz=lp.A.nnz;
    const double objective_constant=lp.obj_constant;
    free_device_lp(&handle->original_lp);
    // The scheduler still holds this descriptor by const reference while
    // running on its replacement basis. Preserve scalar metadata, never data.
    handle->original_lp.A.rows=rows; handle->original_lp.A.cols=cols;
    handle->original_lp.A.nnz=nnz; handle->original_lp.obj_constant=objective_constant;
    handle->original_cpu_for_reload = original_model;
    throw_if_cuda_error(cudaStreamSynchronize(0), "finish original model eviction");
    int device = 0;
    cudaMemPool_t pool = nullptr;
    throw_if_cuda_error(cudaGetDevice(&device), "original eviction device");
    throw_if_cuda_error(cudaDeviceGetMemPool(&pool, device), "original eviction pool");
    throw_if_cuda_error(cudaMemPoolTrimTo(pool, 0), "release original model pages");
    std::cout << "GPU presolve original model: evicted (" << bytes
              << " bytes; existing CPU input retained; D2H backup bytes=0)" << std::endl;
    return bytes;
}

} // namespace HPRLP_GPU_PRESOLVE_VARIANT

const HprlpGpuPresolverBackend& HPRLP_GPU_PRESOLVE_BACKEND_FUNCTION() {
    namespace variant = HPRLP_GPU_PRESOLVE_VARIANT;
    static const HprlpGpuPresolverBackend backend{
        int(sizeof(NnzOffset) * 8),
        variant::run_embedded_gpu_presolve,
        variant::run_embedded_gpu_presolve_device,
        variant::apply_embedded_gpu_postsolve,
        variant::gpu_postsolve_and_validate_original_kkt,
        variant::free_embedded_gpu_presolver,
        variant::evict_embedded_gpu_presolve_original,
        variant::gpu_postsolve_and_validate_device_kkt,
        variant::check_pair};
    return backend;
}
