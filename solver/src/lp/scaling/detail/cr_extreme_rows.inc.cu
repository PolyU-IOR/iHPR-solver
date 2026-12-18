// Accepted exact extreme-row path, ordered unroll 8 (no warp reassociation).
struct CrExtremeActivity {
    unsigned int rows, invalid_rows;
    unsigned long long edges;
};

__global__ void cr_extreme_activity_kernel(int rows, int nnz, const int *offsets,
                                           CrExtremeActivity *activity) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int start = offsets[row], end = offsets[row + 1];
    if (start < 0 || end < start || end > nnz) {
        atomicAdd(&activity->invalid_rows, 1U);
        return;
    }
    const int degree = end - start;
    if (degree > hprlp::cr::extreme_row_threshold) {
        atomicAdd(&activity->rows, 1U);
        atomicAdd(&activity->edges, static_cast<unsigned long long>(degree));
    }
}

__global__ void cr_extreme_fused_ordered_update_kernel(
    int extreme_row_count,
    const int *extreme_row_ids,
    const int *rowPtr,
    const int *colIndex,
    const HPRLP_FLOAT *neg_log_abs_value,
    const HPRLP_FLOAT *other_log_scale,
    HPRLP_FLOAT *result) {
    const int extreme_row_index = blockIdx.x;
    if (extreme_row_index >= extreme_row_count) {
        return;
    }
    __shared__ HPRLP_FLOAT staged_terms[hprlp::cr::extreme_tile_size];
    const int row = extreme_row_ids[extreme_row_index];
    const int start = rowPtr[row];
    const int end = rowPtr[row + 1];
    HPRLP_FLOAT sum = 0.0;
    for (long long tile_start = start; tile_start < end;
         tile_start += blockDim.x) {
        const long long edge = tile_start + threadIdx.x;
        if (edge < end) {
            staged_terms[threadIdx.x] =
                neg_log_abs_value[edge] - other_log_scale[colIndex[edge]];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int remaining = static_cast<int>(end - tile_start);
            const int tile_count =
                remaining < blockDim.x ? remaining : blockDim.x;
            int offset = 0;
            for (; offset + 7 < tile_count; offset += 8) {
                sum += staged_terms[offset];
                sum += staged_terms[offset + 1];
                sum += staged_terms[offset + 2];
                sum += staged_terms[offset + 3];
                sum += staged_terms[offset + 4];
                sum += staged_terms[offset + 5];
                sum += staged_terms[offset + 6];
                sum += staged_terms[offset + 7];
            }
            for (; offset < tile_count; ++offset) {
                sum += staged_terms[offset];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        result[row] = sum / static_cast<HPRLP_FLOAT>(end - start);
    }
}


struct CrExtremePlan {
    CrOptionalBuffer<int> ids;
    int count = 0, edges = 0;
    unsigned int screened_rows = 0;
    unsigned long long screened_edges = 0;
    bool low_average_suppressed = false;

    bool prepare(const sparseMatrix *matrix, bool requested) {
        if (!requested || hprlp_sparse_has_64bit_offsets(matrix) ||
            matrix->numElements > std::numeric_limits<int>::max()) return false;
        if (!requested || matrix->row == 0 || matrix->numElements == 0) return false;
        CrOptionalBuffer<CrExtremeActivity> device_activity;
        if (!device_activity.allocate(1)) return false;
        CUDA_CHECK(cudaMemset(device_activity.data, 0, sizeof(CrExtremeActivity)));
        cr_extreme_activity_kernel<<<numBlocks(matrix->row), numThreads>>>(
            matrix->row, matrix->numElements, matrix->rowPtr, device_activity.data);
        CUDA_CHECK(cudaGetLastError());
        CrExtremeActivity activity{};
        CUDA_CHECK(cudaMemcpy(&activity, device_activity.data, sizeof(activity),
                              cudaMemcpyDeviceToHost));
        if (activity.invalid_rows != 0 || activity.rows > static_cast<unsigned int>(matrix->row) ||
            activity.edges > static_cast<unsigned long long>(matrix->numElements)) {
            throw std::runtime_error("invalid CR extreme-row screening");
        }
        screened_rows = activity.rows;
        screened_edges = activity.edges;
        if (activity.rows == 0) return false;
        if (!hprlp::cr::extreme_worth_using(activity.rows, activity.edges)) {
            low_average_suppressed = true;
            return false;
        }
        try {
            std::vector<int> offsets(static_cast<std::size_t>(matrix->row) + 1);
            CUDA_CHECK(cudaMemcpy(offsets.data(), matrix->rowPtr,
                                  offsets.size() * sizeof(int), cudaMemcpyDeviceToHost));
            if (offsets.front() != 0 || offsets.back() != matrix->numElements) {
                throw std::runtime_error("invalid CR extreme-row CSR bounds");
            }
            std::vector<int> host_ids;
            host_ids.reserve(activity.rows);
            unsigned long long host_edges = 0;
            for (int row = 0; row < matrix->row; ++row) {
                const int start = offsets[row], end = offsets[row + 1];
                if (start < 0 || end < start || end > matrix->numElements) {
                    throw std::runtime_error("invalid CR extreme-row CSR ordering");
                }
                if (end - start > hprlp::cr::extreme_row_threshold) {
                    host_ids.push_back(row);
                    host_edges += end - start;
                }
            }
            if (host_ids.size() != activity.rows || host_edges != activity.edges) {
                throw std::runtime_error("CR extreme GPU/host classification mismatch");
            }
            if (!ids.allocate(host_ids.size())) return false;
            CUDA_CHECK(cudaMemcpy(ids.data, host_ids.data(),
                                  host_ids.size() * sizeof(int), cudaMemcpyHostToDevice));
            count = static_cast<int>(host_ids.size());
            edges = static_cast<int>(host_edges);
            return true;
        } catch (const std::bad_alloc &) {
            return false;
        }
    }

    void launch(const sparseMatrix *matrix, const HPRLP_FLOAT *logs,
                const HPRLP_FLOAT *other, HPRLP_FLOAT *result) const {
        if (count == 0) return;
        cr_extreme_fused_ordered_update_kernel<<<count, hprlp::cr::extreme_tile_size>>>(
            count, ids.data, matrix->rowPtr, matrix->colIndex, logs, other, result);
        CUDA_CHECK(cudaGetLastError());
    }
};
