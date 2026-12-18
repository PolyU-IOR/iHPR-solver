// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Build row buckets used by the sieved fused/specialized launchers.

void build_row_buckets(
    const std::vector<int> &row_ptr,
    int **short_rows,
    int *short_count,
    int **warp_rows,
    int *warp_count,
    cudaStream_t stream) {
    std::vector<int> short_host;
    std::vector<int> warp_host;
    short_host.reserve(row_ptr.size());
    warp_host.reserve(row_ptr.size() / 2);
    for (int row = 0; row + 1 < static_cast<int>(row_ptr.size()); ++row) {
        if (row_ptr[row + 1] - row_ptr[row] <= 16) {
            short_host.push_back(row);
        } else {
            warp_host.push_back(row);
        }
    }
    *short_count = static_cast<int>(short_host.size());
    *warp_count = static_cast<int>(warp_host.size());
    allocate_device(short_rows, short_host.size());
    allocate_device(warp_rows, warp_host.size());
    if (!short_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *short_rows, short_host.data(), short_host.size() * sizeof(int),
        cudaMemcpyHostToDevice, stream));
    if (!warp_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *warp_rows, warp_host.data(), warp_host.size() * sizeof(int),
        cudaMemcpyHostToDevice, stream));
}

void build_signed_combined_buckets(
    const std::vector<int> &row_ptr,
    int **medium_rows,
    int *medium_count,
    int **long_rows,
    int *long_count,
    cudaStream_t stream) {
    std::vector<int> medium_host;
    std::vector<int> long_host;
    medium_host.reserve(row_ptr.size() / 2);
    long_host.reserve(row_ptr.size() / 64);
    for (int row = 0; row + 1 < static_cast<int>(row_ptr.size()); ++row) {
        const int row_nnz = row_ptr[row + 1] - row_ptr[row];
        const HPRLPRowBucket bucket = hprlp_row_bucket(row_nnz);
        if (bucket == HPRLP_ROW_WARP) {
            medium_host.push_back(row);
        } else if (bucket == HPRLP_ROW_BLOCK) {
            long_host.push_back(row);
        }
    }
    *medium_count = static_cast<int>(medium_host.size());
    *long_count = static_cast<int>(long_host.size());
    allocate_device(medium_rows, medium_host.size());
    allocate_device(long_rows, long_host.size());
    if (!medium_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *medium_rows, medium_host.data(), medium_host.size() * sizeof(int),
        cudaMemcpyHostToDevice, stream));
    if (!long_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *long_rows, long_host.data(), long_host.size() * sizeof(int),
        cudaMemcpyHostToDevice, stream));
}

void build_signed_empty_batch_rows(
    const std::vector<int> &row_ptr,
    int **short_nonempty_rows,
    int *short_nonempty_count,
    int **empty_rows,
    int *empty_count,
    cudaStream_t stream) {
    std::vector<int> short_nonempty_host;
    std::vector<int> empty_host;
    short_nonempty_host.reserve(row_ptr.size() / 2);
    empty_host.reserve(row_ptr.size() / 2);
    for (int row = 0; row + 1 < static_cast<int>(row_ptr.size()); ++row) {
        const int row_nnz = row_ptr[row + 1] - row_ptr[row];
        if (row_nnz == 0) {
            empty_host.push_back(row);
        } else if (row_nnz <= HPRLP_SCALAR_ROW_MAX_NNZ) {
            short_nonempty_host.push_back(row);
        }
    }
    *short_nonempty_count =
        static_cast<int>(short_nonempty_host.size());
    *empty_count = static_cast<int>(empty_host.size());
    allocate_device(short_nonempty_rows, short_nonempty_host.size());
    allocate_device(empty_rows, empty_host.size());
    if (!short_nonempty_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *short_nonempty_rows, short_nonempty_host.data(),
        short_nonempty_host.size() * sizeof(int), cudaMemcpyHostToDevice,
        stream));
    if (!empty_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *empty_rows, empty_host.data(), empty_host.size() * sizeof(int),
        cudaMemcpyHostToDevice, stream));
}

void build_scan_empty_batch_rows(
    const std::vector<int> &row_ptr,
    int **short_nonempty_rows,
    int *short_nonempty_count,
    int *empty_count,
    int minimum_empty_percent,
    cudaStream_t stream) {
    std::vector<int> short_nonempty_host;
    short_nonempty_host.reserve(row_ptr.size() / 8);
    int empty_host_count = 0;
    for (int row = 0; row + 1 < static_cast<int>(row_ptr.size()); ++row) {
        const int row_nnz = row_ptr[row + 1] - row_ptr[row];
        if (row_nnz == 0) {
            ++empty_host_count;
        } else if (row_nnz <= HPRLP_SCALAR_ROW_MAX_NNZ) {
            short_nonempty_host.push_back(row);
        }
    }
    *empty_count = empty_host_count;
    const std::size_t row_count = row_ptr.empty() ? 0 : row_ptr.size() - 1;
    if (empty_host_count == 0 ||
        static_cast<long long>(empty_host_count) * 100 <
            static_cast<long long>(row_count) *
                minimum_empty_percent) {
        *short_nonempty_rows = nullptr;
        *short_nonempty_count = 0;
        return;
    }
    *short_nonempty_count =
        static_cast<int>(short_nonempty_host.size());
    allocate_device(short_nonempty_rows, short_nonempty_host.size());
    if (!short_nonempty_host.empty()) CUDA_CHECK(cudaMemcpyAsync(
        *short_nonempty_rows, short_nonempty_host.data(),
        short_nonempty_host.size() * sizeof(int), cudaMemcpyHostToDevice,
        stream));
}

void build_device_medium_long_buckets(
    const int *row_ptr,
    int row_count,
    int medium_count,
    int long_count,
    int **row_buckets,
    int **medium_rows,
    int **long_rows,
    int *scratch_counts,
    cudaStream_t stream) {
    *row_buckets = nullptr;
    *medium_rows = nullptr;
    *long_rows = nullptr;
    if (row_count <= 0 || (medium_count <= 0 && long_count <= 0)) return;
    allocate_device(row_buckets, row_count);
    CUDA_CHECK(cudaMemsetAsync(
        scratch_counts, 0, 2 * sizeof(int), stream));
    collect_sieved_medium_long_rows_kernel<<<
        HPRLP_NUM_BLOCKS(row_count), HPRLP_NUM_THREADS, 0, stream>>>(
        row_ptr, *row_buckets, scratch_counts, row_count);
    if (medium_count > 0) *medium_rows = *row_buckets;
    if (long_count > 0) {
        *long_rows = *row_buckets + row_count - long_count;
    }
}

void build_device_empty_short_buckets(
    const int *row_ptr,
    int row_count,
    int short_nonempty_count,
    int empty_count,
    int **row_buckets,
    int **short_nonempty_rows,
    int **empty_rows,
    int *scratch_counts,
    cudaStream_t stream) {
    *row_buckets = nullptr;
    *short_nonempty_rows = nullptr;
    *empty_rows = nullptr;
    if (row_count <= 0 ||
        (short_nonempty_count <= 0 && empty_count <= 0)) return;
    allocate_device(row_buckets, row_count);
    CUDA_CHECK(cudaMemsetAsync(
        scratch_counts, 0, 2 * sizeof(int), stream));
    collect_sieved_empty_short_rows_kernel<<<
        HPRLP_NUM_BLOCKS(row_count), HPRLP_NUM_THREADS, 0, stream>>>(
        row_ptr, *row_buckets, scratch_counts, row_count);
    if (short_nonempty_count > 0) {
        *short_nonempty_rows = *row_buckets;
    }
    if (empty_count > 0) {
        *empty_rows = *row_buckets + row_count - empty_count;
    }
}
