#include "scaling.h"
#include "extended_rms_scaling.cuh"
#include "../../common/scope_exit.h"
#include "cr_policy.h"
#include "../../gpu/memory/compressible_memory.h"
#include "ruiz.h"
#include "../kernels/shared/ruiz_kernels.cuh"

#include <cstddef>
#include <cmath>
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <iostream>

#include "detail/ruiz_dispatch.inc.cu"

namespace {

#include "detail/cr_update_kernels.inc.cu"
#include "detail/cr_degree_groups.inc.cu"
#include "detail/cr_wide_kernels.inc.cu"
#include "detail/cr_diagnostics.inc.cu"

__global__ void exp_clamp_kernel(HPRLP_FLOAT *log_scale, int n) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        log_scale[idx] = fmin(fmax(exp(log_scale[idx]), 1e-30), 1e30);
    }
}

__global__ void apply_curtis_reid_csr_kernel(
    int rows, const int *row_ptr, const int *col_index,
    HPRLP_FLOAT *values, const HPRLP_FLOAT *row_scale,
    const HPRLP_FLOAT *col_scale) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    const int start = row < rows ? row_ptr[row] : 0;
    const int end = row < rows ? row_ptr[row + 1] : 0;
    const bool cooperative =
        row < rows && end - start > kScalingCooperativeRowThreshold;

    unsigned cooperative_rows =
        __ballot_sync(kScalingFullWarpMask, cooperative);
    while (cooperative_rows != 0u) {
        const int owner_lane = __ffs(cooperative_rows) - 1;
        const int cooperative_row =
            __shfl_sync(kScalingFullWarpMask, row, owner_lane);
        const int cooperative_start =
            __shfl_sync(kScalingFullWarpMask, start, owner_lane);
        const int cooperative_end =
            __shfl_sync(kScalingFullWarpMask, end, owner_lane);
        const HPRLP_FLOAT row_factor = row_scale[cooperative_row];

        for (int index = cooperative_start + lane;
             index < cooperative_end; index += warpSize) {
            values[index] *=
                row_factor * col_scale[col_index[index]];
        }
        __syncwarp(kScalingFullWarpMask);
        cooperative_rows &= cooperative_rows - 1u;
    }

    if (row >= rows || cooperative) {
        return;
    }
    const HPRLP_FLOAT row_factor = row_scale[row];
    for (int index = start; index < end; ++index) {
        values[index] *= row_factor * col_scale[col_index[index]];
    }
}

__global__ void reduce_extrema_kernel(
    const HPRLP_FLOAT *min_input, const HPRLP_FLOAT *max_input, int n,
    HPRLP_FLOAT *min_output, HPRLP_FLOAT *max_output) {
    extern __shared__ HPRLP_FLOAT shared[];
    HPRLP_FLOAT *shared_min = shared;
    HPRLP_FLOAT *shared_max = shared + blockDim.x;
    const int thread = threadIdx.x;
    const int index = 2 * blockIdx.x * blockDim.x + thread;

    HPRLP_FLOAT local_min = INFINITY;
    HPRLP_FLOAT local_max = -INFINITY;
    if (index < n) {
        local_min = min_input[index];
        local_max = max_input[index];
    }
    if (index + blockDim.x < n) {
        local_min = fmin(local_min, min_input[index + blockDim.x]);
        local_max = fmax(local_max, max_input[index + blockDim.x]);
    }
    shared_min[thread] = local_min;
    shared_max[thread] = local_max;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (thread < stride) {
            shared_min[thread] = fmin(shared_min[thread], shared_min[thread + stride]);
            shared_max[thread] = fmax(shared_max[thread], shared_max[thread + stride]);
        }
        __syncthreads();
    }
    if (thread == 0) {
        min_output[blockIdx.x] = shared_min[0];
        max_output[blockIdx.x] = shared_max[0];
    }
}

void device_extrema(const HPRLP_FLOAT *values, int n,
                    HPRLP_FLOAT *minimum, HPRLP_FLOAT *maximum) {
    const int threads = 256;
    int count = (n + 2 * threads - 1) / (2 * threads);
    HPRLP_FLOAT *min_a = nullptr;
    HPRLP_FLOAT *max_a = nullptr;
    HPRLP_FLOAT *min_b = nullptr;
    HPRLP_FLOAT *max_b = nullptr;
    CUDA_CHECK(hprlp_device_malloc_capacity(&min_a, count * sizeof(HPRLP_FLOAT)));
    CUDA_CHECK(hprlp_device_malloc_capacity(&max_a, count * sizeof(HPRLP_FLOAT)));
    CUDA_CHECK(hprlp_device_malloc_capacity(&min_b, count * sizeof(HPRLP_FLOAT)));
    CUDA_CHECK(hprlp_device_malloc_capacity(&max_b, count * sizeof(HPRLP_FLOAT)));

    const std::size_t shared_bytes = 2 * threads * sizeof(HPRLP_FLOAT);
    reduce_extrema_kernel<<<count, threads, shared_bytes>>>(
        values, values, n, min_a, max_a);
    while (count > 1) {
        const int next_count = (count + 2 * threads - 1) / (2 * threads);
        reduce_extrema_kernel<<<next_count, threads, shared_bytes>>>(
            min_a, max_a, count, min_b, max_b);
        HPRLP_FLOAT *swap_min = min_a;
        HPRLP_FLOAT *swap_max = max_a;
        min_a = min_b;
        max_a = max_b;
        min_b = swap_min;
        max_b = swap_max;
        count = next_count;
    }
    CUDA_CHECK(cudaMemcpy(minimum, min_a, sizeof(HPRLP_FLOAT), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(maximum, max_a, sizeof(HPRLP_FLOAT), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(min_a));
    CUDA_CHECK(cudaFree(max_a));
    CUDA_CHECK(cudaFree(min_b));
    CUDA_CHECK(cudaFree(max_b));
}

bool curtis_reid_scale_spread_is_safe(
    const HPRLP_FLOAT *row_log_scale, int m,
    const HPRLP_FLOAT *col_log_scale, int n) {
    HPRLP_FLOAT row_min = 0.0;
    HPRLP_FLOAT row_max = 0.0;
    HPRLP_FLOAT col_min = 0.0;
    HPRLP_FLOAT col_max = 0.0;
    device_extrema(row_log_scale, m, &row_min, &row_max);
    device_extrema(col_log_scale, n, &col_min, &col_max);

    const HPRLP_FLOAT max_log_range = std::log(1.0e8);
    const HPRLP_FLOAT row_range = std::fmax(row_max - row_min, 0.0);
    const HPRLP_FLOAT col_range = std::fmax(col_max - col_min, 0.0);
    const bool accepted = std::isfinite(row_min) && std::isfinite(row_max) &&
        std::isfinite(col_min) && std::isfinite(col_max) &&
        row_range <= max_log_range && col_range <= max_log_range;
    if (!accepted) {
        std::cerr << "Curtis-Reid scaling rejected: candidate scale spread "
                     "exceeds the safety threshold; leaving the LP unchanged "
                     "by Curtis-Reid\n";
    }
    return accepted;
}

void apply_curtis_reid_scaling(LP_info_gpu *lp_info_gpu,
                               HPRLP_FLOAT *rowNormA,
                               HPRLP_FLOAT *colNormA,
                               HPRLP_FLOAT *tempNorm1,
                               HPRLP_FLOAT *tempNorm2) {
    set_vector_value_device(tempNorm1, lp_info_gpu->m, 0.0);
    set_vector_value_device(tempNorm2, lp_info_gpu->n, 0.0);

    const std::int64_t a_nonzeros = lp_info_gpu->A->numElements;
    const std::int64_t at_nonzeros = lp_info_gpu->AT->numElements;
    const bool large_offsets =
        hprlp_sparse_has_64bit_offsets(lp_info_gpu->A);
    const std::size_t cache_entries =
        static_cast<std::size_t>(a_nonzeros) +
        static_cast<std::size_t>(at_nonzeros);
    // Own the cache on exceptional diagnostic/planning exits as well.
    CrOptionalBuffer<HPRLP_FLOAT> log_cache;
    CUDA_CHECK(cudaGetLastError());
    std::size_t available=0,total=0;
    CUDA_CHECK(cudaMemGetInfo(&available,&total));
    const auto headroom=std::max<std::size_t>(1024ULL*1024*1024,total/20);
    const bool cache_fits=available>=headroom &&
        cache_entries<=(available-headroom)/sizeof(HPRLP_FLOAT);
    const cudaError_t cache_status = cache_fits ? cudaMalloc(
        &log_cache.data, cache_entries * sizeof(HPRLP_FLOAT)) : cudaErrorMemoryAllocation;
    const bool use_log_cache = cache_status == cudaSuccess;
    if (!use_log_cache) {
        // Preserve the original arithmetic path if the temporary cache does
        // not fit.  Clear only the allocation error before continuing.
        cudaGetLastError();
    }
    HPRLP_FLOAT *neg_log_abs_storage = log_cache.data;
    HPRLP_FLOAT *neg_log_abs_a = neg_log_abs_storage;
    HPRLP_FLOAT *neg_log_abs_at = use_log_cache
        ? neg_log_abs_storage + static_cast<std::size_t>(a_nonzeros) : nullptr;

    // A and AT values do not change during the Curtis--Reid fixed-point
    // iteration.  Cache exactly the same per-entry expression that the
    // original row-ordered loop evaluated on every pass.  The subsequent
    // accumulation order, row/column update order, and scaling applications
    // remain unchanged.
    if (use_log_cache) {
        if (large_offsets) {
            const int blocks_a = static_cast<int>(std::min<std::int64_t>(
                65535, (a_nonzeros + HPRLP_NUM_THREADS - 1) /
                    HPRLP_NUM_THREADS));
            const int blocks_at = static_cast<int>(std::min<std::int64_t>(
                65535, (at_nonzeros + HPRLP_NUM_THREADS - 1) /
                    HPRLP_NUM_THREADS));
            curtis_reid_neg_log_abs_kernel64<<<blocks_a, HPRLP_NUM_THREADS>>>(
                static_cast<std::size_t>(a_nonzeros), lp_info_gpu->A->value,
                neg_log_abs_a);
            curtis_reid_neg_log_abs_kernel64<<<blocks_at, HPRLP_NUM_THREADS>>>(
                static_cast<std::size_t>(at_nonzeros), lp_info_gpu->AT->value,
                neg_log_abs_at);
        } else {
            curtis_reid_neg_log_abs_kernel<<<
                HPRLP_NUM_BLOCKS(a_nonzeros), HPRLP_NUM_THREADS>>>(
                static_cast<int>(a_nonzeros), lp_info_gpu->A->value,
                neg_log_abs_a);
            curtis_reid_neg_log_abs_kernel<<<
                HPRLP_NUM_BLOCKS(at_nonzeros), HPRLP_NUM_THREADS>>>(
                static_cast<int>(at_nonzeros), lp_info_gpu->AT->value,
                neg_log_abs_at);
        }
    }

    CrDegreePlan a_plan, at_plan;
    CrExtremePlan a_extreme, at_extreme;
    const bool extreme_requested = use_log_cache && !large_offsets &&
        hprlp::cr::enabled(std::getenv("HPRLP_CR_EXTREME_ROWS"),
                           hprlp::constants::DEFAULT_CR_EXTREME_ROWS);
    if (a_extreme.prepare(lp_info_gpu->A, extreme_requested)) {
        a_plan.max_degree = hprlp::cr::extreme_row_threshold;
        a_plan.excluded_edges = a_extreme.edges;
    }
    if (at_extreme.prepare(lp_info_gpu->AT, extreme_requested)) {
        at_plan.max_degree = hprlp::cr::extreme_row_threshold;
        at_plan.excluded_edges = at_extreme.edges;
    }
    const bool group_requested = use_log_cache && !large_offsets &&
        hprlp::cr::enabled(std::getenv("HPRLP_CR_DEGREE_GROUP_ROWS"),
                           hprlp::constants::DEFAULT_CR_DEGREE_GROUP_ROWS);
    a_plan.prepare(lp_info_gpu->A, group_requested);
    at_plan.prepare(lp_info_gpu->AT, group_requested);

    for (int i = 0; i < 20; ++i) {
        if (use_log_cache && !large_offsets) {
            launch_cr_planned_update(lp_info_gpu->A, neg_log_abs_a,
                                     tempNorm2, tempNorm1, a_plan, a_extreme);
            launch_cr_planned_update(lp_info_gpu->AT, neg_log_abs_at,
                                     tempNorm1, tempNorm2, at_plan, at_extreme);
            a_plan.finish_round(lp_info_gpu->A);
            at_plan.finish_round(lp_info_gpu->AT);
        } else {
            launch_cr_reference_update(lp_info_gpu->A,
                use_log_cache ? neg_log_abs_a : nullptr, tempNorm2, tempNorm1);
            launch_cr_reference_update(lp_info_gpu->AT,
                use_log_cache ? neg_log_abs_at : nullptr, tempNorm1, tempNorm2);
        }
    }

    if (hprlp::cr::enabled(std::getenv("HPRLP_CR_DIAGNOSTICS"))) {
        std::printf("CR_PRECOMPUTE_LOG=%s\n", use_log_cache ? "enabled" : "disabled_allocation_fallback");
        print_cr_schedule("A", a_plan, a_extreme);
        print_cr_schedule("AT", at_plan, at_extreme);
    }
    if (hprlp::cr::enabled(std::getenv("HPRLP_CR_FINGERPRINT"))) {
        std::printf("CR_LOG_SCALE_ROW_FNV64=%016llx\n",
                    static_cast<unsigned long long>(cr_device_fingerprint(tempNorm1, lp_info_gpu->m)));
        std::printf("CR_LOG_SCALE_COL_FNV64=%016llx\n",
                    static_cast<unsigned long long>(cr_device_fingerprint(tempNorm2, lp_info_gpu->n)));
    }
    if (hprlp::cr::enabled(std::getenv("HPRLP_CR_VERIFY"))) {
        verify_cr_log_scales(lp_info_gpu, neg_log_abs_a, neg_log_abs_at, tempNorm1, tempNorm2);
    }

    const bool scale_spread_is_safe = curtis_reid_scale_spread_is_safe(
        tempNorm1, lp_info_gpu->m, tempNorm2, lp_info_gpu->n);
    if (use_log_cache) {
        log_cache.clear();
    }
    if (!scale_spread_is_safe) {
        return;
    }

    exp_clamp_kernel<<<HPRLP_NUM_BLOCKS(lp_info_gpu->m), HPRLP_NUM_THREADS>>>(tempNorm1, lp_info_gpu->m);
    exp_clamp_kernel<<<HPRLP_NUM_BLOCKS(lp_info_gpu->n), HPRLP_NUM_THREADS>>>(tempNorm2, lp_info_gpu->n);

    vector_dot_product(rowNormA, tempNorm1, rowNormA, lp_info_gpu->m, true);
    vector_dot_product(colNormA, tempNorm2, colNormA, lp_info_gpu->n, true);

    // Match Julia's single expression `value *= row_scale * col_scale`.
    // Applying the two factors in separate kernels changes rounding before the
    // first solver iteration on very large models.
    if (large_offsets) {
        if (hprlp_sparse_has_64bit_column_indices(lp_info_gpu->A)) {
            apply_curtis_reid_csr_kernel64<<<
                HPRLP_NUM_BLOCKS(lp_info_gpu->m), HPRLP_NUM_THREADS>>>(
                lp_info_gpu->m, lp_info_gpu->A->rowPtr64,
                lp_info_gpu->A->colIndex64, lp_info_gpu->A->value,
                tempNorm1, tempNorm2);
        } else {
            apply_curtis_reid_csr_kernel64<<<
                HPRLP_NUM_BLOCKS(lp_info_gpu->m), HPRLP_NUM_THREADS>>>(
                lp_info_gpu->m, lp_info_gpu->A->rowPtr64,
                lp_info_gpu->A->colIndex, lp_info_gpu->A->value,
                tempNorm1, tempNorm2);
        }
        if (hprlp_sparse_has_64bit_column_indices(lp_info_gpu->AT)) {
            apply_curtis_reid_csr_kernel64<<<
                HPRLP_NUM_BLOCKS(lp_info_gpu->n), HPRLP_NUM_THREADS>>>(
                lp_info_gpu->n, lp_info_gpu->AT->rowPtr64,
                lp_info_gpu->AT->colIndex64, lp_info_gpu->AT->value,
                tempNorm2, tempNorm1);
        } else {
            apply_curtis_reid_csr_kernel64<<<
                HPRLP_NUM_BLOCKS(lp_info_gpu->n), HPRLP_NUM_THREADS>>>(
                lp_info_gpu->n, lp_info_gpu->AT->rowPtr64,
                lp_info_gpu->AT->colIndex, lp_info_gpu->AT->value,
                tempNorm2, tempNorm1);
        }
    } else {
        apply_curtis_reid_csr_kernel<<<
            HPRLP_NUM_BLOCKS(lp_info_gpu->m), HPRLP_NUM_THREADS>>>(
            lp_info_gpu->m, lp_info_gpu->A->rowPtr,
            lp_info_gpu->A->colIndex, lp_info_gpu->A->value,
            tempNorm1, tempNorm2);
        apply_curtis_reid_csr_kernel<<<
            HPRLP_NUM_BLOCKS(lp_info_gpu->n), HPRLP_NUM_THREADS>>>(
            lp_info_gpu->n, lp_info_gpu->AT->rowPtr,
            lp_info_gpu->AT->colIndex, lp_info_gpu->AT->value,
            tempNorm2, tempNorm1);
    }

    vector_dot_product(lp_info_gpu->AL, tempNorm1, lp_info_gpu->AL, lp_info_gpu->m, false);
    vector_dot_product(lp_info_gpu->AU, tempNorm1, lp_info_gpu->AU, lp_info_gpu->m, false);
    vector_dot_product(lp_info_gpu->c, tempNorm2, lp_info_gpu->c, lp_info_gpu->n, false);
    vector_dot_product(lp_info_gpu->l, tempNorm2, lp_info_gpu->l, lp_info_gpu->n, true);
    vector_dot_product(lp_info_gpu->u, tempNorm2, lp_info_gpu->u, lp_info_gpu->n, true);
}

} // namespace


void scaling(LP_info_gpu *lp_info_gpu, Scaling_info* scaling_info, const HPRLP_parameters *param, cublasHandle_t cublasHandle, bool use_extended_rms) {
    scaling(lp_info_gpu,scaling_info,param,cublasHandle,use_extended_rms,false);
}

void scaling(LP_info_gpu *lp_info_gpu, Scaling_info* scaling_info, const HPRLP_parameters *param, cublasHandle_t cublasHandle, bool use_extended_rms, bool preserve_rms_order) {
    int m = lp_info_gpu->m;
    int n = lp_info_gpu->n;

    create_zero_vector_device(scaling_info->row_norm, m);
    create_zero_vector_device(scaling_info->col_norm, n);
    // Legacy bound copies have no consumers; avoid two extra n-vectors.
    // Keep fields null for compatibility with cleanup and public layout.
    scaling_info->l_org = nullptr;
    scaling_info->u_org = nullptr;

    HPRLP_FLOAT *rowNormA = scaling_info->row_norm;
    HPRLP_FLOAT *colNormA = scaling_info->col_norm;
    HPRLP_FLOAT *tempNorm1 = nullptr;
    HPRLP_FLOAT *tempNorm2 = nullptr;
    HPRLP_FLOAT *b = nullptr;
    auto scratch_cleanup = hprlp::make_scope_exit([&] {
        if (b) cudaFree(b);
        if (tempNorm1) cudaFree(tempNorm1);
        if (tempNorm2) cudaFree(tempNorm2);
    });

    create_zero_vector_device(tempNorm1, m);
    create_zero_vector_device(tempNorm2, n);

    set_vector_value_device(rowNormA, m, 1.0);
    set_vector_value_device(colNormA, n, 1.0);


    CUDA_CHECK(hprlp_device_malloc_capacity(&b, m * sizeof(HPRLP_FLOAT)));

    gen_conceptual_b(lp_info_gpu->AL, lp_info_gpu->AU, b, m);

    scaling_info->norm_b_org = 1 + l2_norm(b, m, cublasHandle);
    scaling_info->norm_c_org = 1 + l2_norm(lp_info_gpu->c, n, cublasHandle);

    if (use_extended_rms) {
        structure_rms::apply_extended_rms_pc_scaling(
            lp_info_gpu, rowNormA, colNormA, param, preserve_rms_order);
    }

    if (param->use_CR_scaling) {
        const bool measure_cr = hprlp::cr::enabled(std::getenv("HPRLP_CR_TIMING"));
        CrTimingEvents cr_events;
        std::chrono::steady_clock::time_point wall_start;
        const bool timing_ready = measure_cr && cr_events.create();
        if (timing_ready) {
            wall_start = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaEventRecord(cr_events.start));
        }
        apply_curtis_reid_scaling(lp_info_gpu, rowNormA, colNormA, tempNorm1, tempNorm2);
        if (timing_ready) {
            CUDA_CHECK(cudaEventRecord(cr_events.stop));
            const float gpu_ms = cr_events.elapsed();
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wall_start).count();
            std::printf("CR_SCALING_GPU_MS=%.6f\n", static_cast<double>(gpu_ms));
            std::printf("CR_SCALING_WALL_MS=%.6f\n", wall_ms);
        }
    }

    if (param->use_Ruiz_scaling){
        hprlp::RuizMatrixScaling ruiz_A(lp_info_gpu->A);
        hprlp::RuizMatrixScaling ruiz_AT(lp_info_gpu->AT);

        for (int i = 0; i < 10; ++i) {
            // find the max value of each row of A
            ruiz_A.max_norm(tempNorm1);
            vector_dot_product(rowNormA, tempNorm1, rowNormA, m, false);

            // AL = AL / tempNorm   ;   AU = AU / tempNorm
            vector_dot_product(lp_info_gpu->AL, tempNorm1, lp_info_gpu->AL, m, true);
            vector_dot_product(lp_info_gpu->AU, tempNorm1, lp_info_gpu->AU, m, true);

            // find the max value of each column of A which is equivalent to each row of AT
            ruiz_AT.max_norm(tempNorm2);
            vector_dot_product(colNormA, tempNorm2, colNormA, n, false);

            // A = A / tempNorm, also for AT
            ruiz_A.divide_rows(tempNorm1);
            ruiz_AT.divide_columns(tempNorm1);

            // A = A / tempNorm, also for AT
            ruiz_AT.divide_rows(tempNorm2);
            ruiz_A.divide_columns(tempNorm2);

            // c = c / tempNorm
            vector_dot_product(lp_info_gpu->c, tempNorm2, lp_info_gpu->c, n, true);

            // l = l * tempNorm, u = u * tempNorm
            vector_dot_product(lp_info_gpu->l, tempNorm2, lp_info_gpu->l, n, false);
            vector_dot_product(lp_info_gpu->u, tempNorm2, lp_info_gpu->u, n, false);
        }
    }

    // Pock and Chambolle scaling
    // compute the sum of each row of A, in tempNorm
    if(param->use_Pock_Chambolle_scaling){
        CSR_A_row_norm(lp_info_gpu->A, tempNorm1, 1);
        vector_dot_product(rowNormA, tempNorm1, rowNormA, m, false);

        // AL = AL / tempNorm   ;   AU = AU / tempNorm
        vector_dot_product(lp_info_gpu->AL, tempNorm1, lp_info_gpu->AL, m, true);
        vector_dot_product(lp_info_gpu->AU, tempNorm1, lp_info_gpu->AU, m, true);

        // compute the sum of each column of A
        CSR_A_row_norm(lp_info_gpu->AT, tempNorm2, 1);
        vector_dot_product(colNormA, tempNorm2, colNormA, n, false);

        // A = A / tempNorm, also for AT
        mul_CSR_A_row(lp_info_gpu->A, tempNorm1, true);
        mul_CSR_AT_row(lp_info_gpu->AT, tempNorm1, true);

        // A = A / tempNorm, also for AT
        mul_CSR_A_row(lp_info_gpu->AT, tempNorm2, true);
        mul_CSR_AT_row(lp_info_gpu->A, tempNorm2, true);

        // c = c / tempNorm
        vector_dot_product(lp_info_gpu->c, tempNorm2, lp_info_gpu->c, n, true);

        // l = l * tempNorm, u = u * tempNorm
        vector_dot_product(lp_info_gpu->l, tempNorm2, lp_info_gpu->l, n, false);
        vector_dot_product(lp_info_gpu->u, tempNorm2, lp_info_gpu->u, n, false);
    }

    if (param->use_bc_scaling){

        gen_conceptual_b(lp_info_gpu->AL, lp_info_gpu->AU, b, m);

        scaling_info->b_scale = 1 + l2_norm(b, m, cublasHandle);
        scaling_info->c_scale = 1 + l2_norm(lp_info_gpu->c, n, cublasHandle);


        // b = b / b_scale, c = c / c_scale
        const HPRLP_FLOAT bs = 1.0 / scaling_info->b_scale;
        const HPRLP_FLOAT cs = 1.0 / scaling_info->c_scale;

        CUBLAS_CHECK(cublasDscal(cublasHandle, m, &bs, lp_info_gpu->AU, 1));
        CUBLAS_CHECK(cublasDscal(cublasHandle, m, &bs, lp_info_gpu->AL, 1));
        CUBLAS_CHECK(cublasDscal(cublasHandle, n, &bs, lp_info_gpu->l, 1));
        CUBLAS_CHECK(cublasDscal(cublasHandle, n, &bs, lp_info_gpu->u, 1));
        CUBLAS_CHECK(cublasDscal(cublasHandle, n, &cs, lp_info_gpu->c, 1));
    }
    else{
        scaling_info->b_scale = 1.0;
        scaling_info->c_scale = 1.0;
    }

    gen_conceptual_b(lp_info_gpu->AL, lp_info_gpu->AU, b, m);

    scaling_info->norm_b = l2_norm(b, m, cublasHandle);
    scaling_info->norm_c = l2_norm(lp_info_gpu->c, n, cublasHandle);

    CUDA_CHECK(cudaFree(b));
    b = nullptr;
    CUDA_CHECK(cudaFree(tempNorm1));
    tempNorm1 = nullptr;
    CUDA_CHECK(cudaFree(tempNorm2));
    tempNorm2 = nullptr;
    scratch_cleanup.release();
}


void free_scaling_info(Scaling_info *scaling_info) {
    /*
     * Free device memory allocated in scaling function.
     */
    if (!scaling_info) return;

    if (scaling_info->row_norm) cudaFree(scaling_info->row_norm);
    if (scaling_info->col_norm) cudaFree(scaling_info->col_norm);
    if (scaling_info->l_org) cudaFree(scaling_info->l_org);
    if (scaling_info->u_org) cudaFree(scaling_info->u_org);
}
