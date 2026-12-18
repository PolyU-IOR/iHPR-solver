// Accepted round-2 degree scheduling from source 9157dead31fb099da945878f66d3ffdca1a84dce.
// Included by scaling.cu, never compiled as an independent translation unit.
constexpr int kCrWarpSize = hprlp::cr::warp_size;
constexpr int kCrDegreeBucketCount = hprlp::cr::bucket_count;

template <typename T> struct CrOptionalBuffer {
    T *data = nullptr;
    CrOptionalBuffer() = default;
    CrOptionalBuffer(const CrOptionalBuffer &) = delete;
    CrOptionalBuffer &operator=(const CrOptionalBuffer &) = delete;
    ~CrOptionalBuffer() { if (data != nullptr) cudaFree(data); }
    void clear() {
        T *old = data;
        data = nullptr;
        if (old != nullptr) CUDA_CHECK(cudaFree(old));
    }
    bool allocate(std::size_t count) {
        if (count == 0) return true;
        const cudaError_t status = cudaMalloc(&data, count * sizeof(T));
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError(); // Clear only the optional allocation failure.
            data = nullptr;
            return false;
        }
        CUDA_CHECK(status);
        return true;
    }
};

struct CrTimingEvents {
    cudaEvent_t start = nullptr, stop = nullptr;
    CrTimingEvents() = default;
    CrTimingEvents(const CrTimingEvents &) = delete;
    CrTimingEvents &operator=(const CrTimingEvents &) = delete;
    ~CrTimingEvents() {
        if (start != nullptr) cudaEventDestroy(start);
        if (stop != nullptr) cudaEventDestroy(stop);
    }
    bool create() {
        const cudaError_t a = cudaEventCreate(&start);
        if (a == cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
        CUDA_CHECK(a);
        const cudaError_t b = cudaEventCreate(&stop);
        if (b == cudaErrorMemoryAllocation) { cudaGetLastError(); return false; }
        CUDA_CHECK(b);
        return true;
    }
    float elapsed() const {
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

struct CrDegreeActivity {
    unsigned long long bucket_counts[kCrDegreeBucketCount];
    int bucket_max_degree[kCrDegreeBucketCount];
    unsigned long long original_warp_work;
    unsigned long long degree_sum;
    unsigned int invalid_rows;
};

__global__ void curtis_reid_precomputed_grouped_update_kernel(
    const int *grouped_row_ids,
    int grouped_row_count,
    const int *rowPtr,
    const int *colIndex,
    const HPRLP_FLOAT *neg_log_abs_value,
    const HPRLP_FLOAT *other_log_scale,
    HPRLP_FLOAT *result) {
    const int grouped_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (grouped_index >= grouped_row_count) {
        return;
    }

    const int row = grouped_row_ids[grouped_index];
    if (row < 0) {
        return;
    }
    const int start = rowPtr[row];
    const int end = rowPtr[row + 1];
    const int count = end - start;
    if (count <= 0) {
        result[row] = 0.0;
        return;
    }

    HPRLP_FLOAT sum = 0.0;
    for (int idx = start; idx < end; ++idx) {
        sum += neg_log_abs_value[idx] - other_log_scale[colIndex[idx]];
    }
    result[row] = sum / static_cast<HPRLP_FLOAT>(count);
}


__global__ void cr_degree_activity_kernel(
    int row_count,
    int nnz,
    const int *rowPtr,
    int max_included_degree,
    CrDegreeActivity *activity) {
    __shared__ unsigned int block_bucket_counts[kCrDegreeBucketCount];
    __shared__ int block_bucket_max_degree[kCrDegreeBucketCount];
    if (threadIdx.x < kCrDegreeBucketCount) {
        block_bucket_counts[threadIdx.x] = 0U;
        block_bucket_max_degree[threadIdx.x] = 0;
    }
    __syncthreads();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    int degree = 0;
    if (row < row_count) {
        const int start = rowPtr[row];
        const int end = rowPtr[row + 1];
        if (start < 0 || end < start || end > nnz) {
            atomicAdd(&activity->invalid_rows, 1U);
        } else {
            const int raw_degree = end - start;
            degree = raw_degree > max_included_degree ? 0 : raw_degree;
        }
        const int bucket = hprlp::cr::degree_bucket(degree);
        atomicAdd(&block_bucket_counts[bucket], 1U);
        atomicMax(&block_bucket_max_degree[bucket], degree);
    }

    int warp_max_degree = degree;
    for (int offset = kCrWarpSize / 2; offset > 0; offset /= 2) {
        const int other_degree =
            __shfl_down_sync(0xffffffff, warp_max_degree, offset);
        warp_max_degree =
            warp_max_degree > other_degree ? warp_max_degree : other_degree;
    }
    if ((threadIdx.x & (kCrWarpSize - 1)) == 0 && warp_max_degree > 0) {
        atomicAdd(
            &activity->original_warp_work,
            static_cast<unsigned long long>(warp_max_degree) *
                static_cast<unsigned long long>(kCrWarpSize));
    }
    unsigned long long warp_degree_sum =
        static_cast<unsigned long long>(degree);
    for (int offset = kCrWarpSize / 2; offset > 0; offset /= 2) {
        warp_degree_sum +=
            __shfl_down_sync(0xffffffff, warp_degree_sum, offset);
    }
    if ((threadIdx.x & (kCrWarpSize - 1)) == 0 && warp_degree_sum > 0ULL) {
        atomicAdd(&activity->degree_sum, warp_degree_sum);
    }
    __syncthreads();

    if (threadIdx.x < kCrDegreeBucketCount) {
        atomicAdd(
            &activity->bucket_counts[threadIdx.x],
            static_cast<unsigned long long>(
                block_bucket_counts[threadIdx.x]));
        atomicMax(
            &activity->bucket_max_degree[threadIdx.x],
            block_bucket_max_degree[threadIdx.x]);
    }
}


struct CrDegreePlan {
    enum class Probe { None, Baseline, Coarse, Fine, Done };
    CrOptionalBuffer<int> ids;
    CrTimingEvents events;
    int count = 0;
    int max_degree = std::numeric_limits<int>::max();
    int excluded_edges = 0;
    Probe probe = Probe::None;
    bool selected = false;
    bool fine_selected = false;
    double original_active = 1.0, predicted_speedup = 1.0;
    float baseline_ms = 0.0f, coarse_ms = 0.0f, fine_ms = 0.0f;

    bool prepare(const sparseMatrix *matrix, bool requested) {
        if (!requested || hprlp_sparse_has_64bit_offsets(matrix) ||
            matrix->numElements > std::numeric_limits<int>::max()) return false;
        const int included_nnz = matrix->numElements - excluded_edges;
        if (!requested || matrix->row == 0 ||
            included_nnz < hprlp::cr::min_group_nnz) return false;
        CrOptionalBuffer<CrDegreeActivity> device_activity;
        if (!device_activity.allocate(1)) return false;
        CUDA_CHECK(cudaMemset(device_activity.data, 0, sizeof(CrDegreeActivity)));
        cr_degree_activity_kernel<<<numBlocks(matrix->row), numThreads>>>(
            matrix->row, matrix->numElements, matrix->rowPtr, max_degree,
            device_activity.data);
        CUDA_CHECK(cudaGetLastError());
        CrDegreeActivity activity{};
        CUDA_CHECK(cudaMemcpy(&activity, device_activity.data, sizeof(activity),
                              cudaMemcpyDeviceToHost));
        unsigned long long rows = 0, grouped_work = 0;
        for (int bucket = 0; bucket < kCrDegreeBucketCount; ++bucket) {
            const auto n = activity.bucket_counts[bucket];
            rows += n;
            const auto padded = ((n + kCrWarpSize - 1) / kCrWarpSize) * kCrWarpSize;
            grouped_work += padded * activity.bucket_max_degree[bucket];
        }
        if (activity.invalid_rows != 0 || rows != static_cast<unsigned long long>(matrix->row) ||
            activity.degree_sum != static_cast<unsigned long long>(included_nnz) ||
            activity.original_warp_work == 0 || grouped_work == 0) {
            throw std::runtime_error("invalid CR degree activity");
        }
        original_active = static_cast<double>(included_nnz) / activity.original_warp_work;
        predicted_speedup = static_cast<double>(activity.original_warp_work) / grouped_work;
        if (!hprlp::cr::structure_worth_grouping(included_nnz, original_active, predicted_speedup) ||
            !events.create()) return false;
        probe = Probe::Baseline;
        return true;
    }

    bool materialize(const sparseMatrix *matrix, bool fine) {
        ids.clear();
        count = 0;
        try {
            std::vector<int> offsets(static_cast<std::size_t>(matrix->row) + 1);
            CUDA_CHECK(cudaMemcpy(offsets.data(), matrix->rowPtr,
                                  offsets.size() * sizeof(int), cudaMemcpyDeviceToHost));
            const auto host_ids = hprlp::cr::grouped_row_ids(
                offsets, matrix->numElements, fine, max_degree);
            if (host_ids.empty() || !ids.allocate(host_ids.size())) return false;
            CUDA_CHECK(cudaMemcpy(ids.data, host_ids.data(),
                                  host_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
            count = static_cast<int>(host_ids.size());
            return true;
        } catch (const std::bad_alloc &) {
            return false; // Optional host scheduling metadata must not prevent a solve.
        }
    }

    bool timing() const {
        return probe == Probe::Baseline || probe == Probe::Coarse || probe == Probe::Fine;
    }
    bool grouped_launch() const {
        return probe == Probe::Coarse || probe == Probe::Fine || selected;
    }
    void finish_round(const sparseMatrix *matrix) {
        if (!timing()) return;
        const float ms = events.elapsed();
        if (probe == Probe::Baseline) {
            baseline_ms = ms;
            probe = hprlp::cr::worth_probing(ms) && materialize(matrix, false)
                ? Probe::Coarse : Probe::Done;
        } else if (probe == Probe::Coarse) {
            coarse_ms = ms;
            selected = hprlp::cr::faster(baseline_ms, ms);
            probe = !selected && materialize(matrix, true) ? Probe::Fine : Probe::Done;
        } else {
            fine_ms = ms;
            selected = hprlp::cr::faster(baseline_ms, ms);
            fine_selected = selected;
            probe = Probe::Done;
        }
        if (probe == Probe::Done && !selected) {
            ids.clear();
            count = 0;
        }
    }
};

#include "cr_extreme_rows.inc.cu"

void launch_cr_planned_update(const sparseMatrix *matrix,
                              const HPRLP_FLOAT *cached_logs,
                              const HPRLP_FLOAT *other, HPRLP_FLOAT *result,
                              const CrDegreePlan &plan,
                              const CrExtremePlan &extreme) {
    if (plan.timing()) CUDA_CHECK(cudaEventRecord(plan.events.start));
    if (plan.grouped_launch()) {
        curtis_reid_precomputed_grouped_update_kernel<<<numBlocks(plan.count), numThreads>>>(
            plan.ids.data, plan.count, matrix->rowPtr, matrix->colIndex,
            cached_logs, other, result);
    } else {
        curtis_reid_log_update_kernel<<<numBlocks(matrix->row), numThreads>>>(
            matrix->row, matrix->rowPtr, matrix->colIndex, matrix->value,
            cached_logs, other, result,
            extreme.count > 0 ? hprlp::cr::extreme_row_threshold : INT32_MAX);
    }
    extreme.launch(matrix, cached_logs, other, result);
    CUDA_CHECK(cudaGetLastError());
    if (plan.timing()) CUDA_CHECK(cudaEventRecord(plan.events.stop));
}
