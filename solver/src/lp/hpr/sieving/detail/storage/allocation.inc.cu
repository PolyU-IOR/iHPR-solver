// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Device allocation, transpose descriptors and solve-lifetime fixed-shift cache.

// Keep Thrust's existing GPU sort/order while making its hidden temporary
// allocation follow the same capacity policy as the explicit work buffers.
struct HPRLP_capacity_scratch_allocator {
    using value_type=char;
    char* allocate(std::ptrdiff_t bytes) {
        void* memory=nullptr;
        const auto status=hprlp_device_malloc_capacity(&memory,static_cast<std::size_t>(bytes));
        if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        return static_cast<char*>(memory);
    }
    void deallocate(char* memory,std::size_t) noexcept { (void)cudaFree(memory); }
};

template <typename T>
void allocate_device(T **pointer, std::size_t count) {
    *pointer = nullptr;
    if (count > 0) {
        CUDA_CHECK(hprlp_device_malloc_capacity(
            reinterpret_cast<void **>(pointer), count * sizeof(T)));
    }
}

template <typename T>
void allocate_device_async(
    T **pointer, std::size_t count, cudaStream_t stream) {
    *pointer = nullptr;
    if (count > 0) {
        auto status=cudaMallocAsync(
            reinterpret_cast<void **>(pointer), count * sizeof(T), stream);
        if(status==cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            status=hprlp_device_malloc_capacity(
                reinterpret_cast<void **>(pointer),count*sizeof(T));
        }
        CUDA_CHECK(status);
    }
}

void ensure_device_byte_capacity(
    void **buffer,
    std::size_t *capacity,
    std::size_t required_bytes) {
    if (required_bytes <= *capacity) return;
    cudaFree(*buffer);
    *buffer = nullptr;
    *capacity = 0;
    if (required_bytes > 0) {
        CUDA_CHECK(hprlp_device_malloc_capacity(buffer, required_bytes));
        *capacity = required_bytes;
    }
}

void free_sparse_matrix(sparseMatrix *matrix) {
    if (matrix == nullptr) return;
    hprlp_device_free(matrix->rowPtr);
    hprlp_device_free(matrix->rowPtr64);
    hprlp_device_free(matrix->colIndex);
    hprlp_device_free(matrix->colIndex64);
    hprlp_device_free(matrix->value);
    *matrix = sparseMatrix{};
}

void free_sparse_matrix_async(
    sparseMatrix *matrix, cudaStream_t stream) {
    if (matrix == nullptr) return;
    if (matrix->rowPtr) CUDA_CHECK(hprlp_device_free_ordered(matrix->rowPtr, stream));
    if (matrix->rowPtr64) CUDA_CHECK(hprlp_device_free_ordered(matrix->rowPtr64, stream));
    if (matrix->colIndex) {
        CUDA_CHECK(hprlp_device_free_ordered(matrix->colIndex, stream));
    }
    if (matrix->colIndex64) {
        CUDA_CHECK(hprlp_device_free_ordered(matrix->colIndex64, stream));
    }
    if (matrix->value) CUDA_CHECK(hprlp_device_free_ordered(matrix->value, stream));
    *matrix = sparseMatrix{};
}

void transpose_csr(
    const sparseMatrix &source,
    sparseMatrix *transpose,
    cudaStream_t stream,
    cusparseHandle_t handle,
    void **construction_temp,
    std::size_t *construction_temp_capacity,
    bool stream_ordered_allocations = false) {
    *transpose = sparseMatrix{};
    transpose->row = source.col;
    transpose->col = source.row;
    transpose->numElements = source.numElements;
    if (stream_ordered_allocations) {
        allocate_device_async(
            &transpose->rowPtr,
            static_cast<std::size_t>(transpose->row) + 1, stream);
    } else {
        allocate_device(&transpose->rowPtr,
                        static_cast<std::size_t>(transpose->row) + 1);
    }
    if (source.numElements == 0) {
        CUDA_CHECK(cudaMemsetAsync(
            transpose->rowPtr, 0,
            (static_cast<std::size_t>(transpose->row) + 1) * sizeof(int),
            stream));
        return;
    }
    if (stream_ordered_allocations) {
        allocate_device_async(
            &transpose->colIndex, source.numElements, stream);
        allocate_device_async(&transpose->value, source.numElements, stream);
    } else {
        allocate_device(&transpose->colIndex, source.numElements);
        allocate_device(&transpose->value, source.numElements);
    }

    check_cusparse(cusparseSetStream(handle, stream),
                   "cusparseSetStream transpose");
    std::size_t buffer_size = 0;
    constexpr cusparseCsr2CscAlg_t algorithm = CUSPARSE_CSR2CSC_ALG1;
    check_cusparse(cusparseCsr2cscEx2_bufferSize(
        handle, source.row, source.col, source.numElements,
        source.value, source.rowPtr, source.colIndex,
        transpose->value, transpose->rowPtr, transpose->colIndex,
        CUDA_R_64F, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
        algorithm, &buffer_size), "transpose buffer size");
    ensure_device_byte_capacity(
        construction_temp, construction_temp_capacity, buffer_size);
    check_cusparse(cusparseCsr2cscEx2(
        handle, source.row, source.col, source.numElements,
        source.value, source.rowPtr, source.colIndex,
        transpose->value, transpose->rowPtr, transpose->colIndex,
        CUDA_R_64F, CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO,
        algorithm, *construction_temp), "transpose csr2csc");
}

void destroy_spmv(CUSPARSE_spmvop_A *a, CUSPARSE_spmvop_AT *at) {
    cusparseHandle_t handle = at != nullptr && at->cusparseHandle != nullptr
        ? at->cusparseHandle
        : (a != nullptr ? a->cusparseHandle : nullptr);
    if (at != nullptr) {
        hprlp_destroy_spmvop(&at->operation);
        if (at->y_bar_cusparseDescr)
            cusparseDestroyDnVec(at->y_bar_cusparseDescr);
        if (at->y_cusparseDescr)
            cusparseDestroyDnVec(at->y_cusparseDescr);
        if (at->ATy_cusparseDescr)
            cusparseDestroyDnVec(at->ATy_cusparseDescr);
        if (at->AT_cusparseDescr)
            cusparseDestroySpMat(at->AT_cusparseDescr);
        *at = CUSPARSE_spmvop_AT{};
    }
    if (a != nullptr) {
        hprlp_destroy_spmvop(&a->unit_operation);
        hprlp_destroy_spmvop(&a->operation);
        if (a->x_bar_cusparseDescr)
            cusparseDestroyDnVec(a->x_bar_cusparseDescr);
        if (a->x_hat_cusparseDescr)
            cusparseDestroyDnVec(a->x_hat_cusparseDescr);
        if (a->x_temp_cusparseDescr)
            cusparseDestroyDnVec(a->x_temp_cusparseDescr);
        if (a->Ax_cusparseDescr)
            cusparseDestroyDnVec(a->Ax_cusparseDescr);
        if (a->A_cusparseDescr)
            cusparseDestroySpMat(a->A_cusparseDescr);
        *a = CUSPARSE_spmvop_A{};
    }
    if (handle != nullptr) cusparseDestroy(handle);
}

// Original model dimensions do not change during a solve. Keep the temporary
// fixed-column vector, its output and their descriptors across sieved
// rebuilds; only their values depend on the current base mask. The output is
// borrowed by row_fixed_shift while a sieved workspace is installed.
struct HPRLP_sieved_fixed_shift_cache {
    HPRLP_FLOAT *values = nullptr;
    HPRLP_FLOAT *shift = nullptr;
    cusparseDnVecDescr_t values_descr = nullptr;
    cusparseDnVecDescr_t shift_descr = nullptr;
    int columns = -1;
    int rows = -1;

    HPRLP_sieved_fixed_shift_cache() = default;
    HPRLP_sieved_fixed_shift_cache(
        const HPRLP_sieved_fixed_shift_cache &) = delete;
    HPRLP_sieved_fixed_shift_cache &operator=(
        const HPRLP_sieved_fixed_shift_cache &) = delete;

    ~HPRLP_sieved_fixed_shift_cache() noexcept { reset(); }

    void reset() noexcept {
        // Descriptors must not outlive their device storage. Cleanup must also
        // work after only one allocation/descriptor creation has succeeded.
        if (values_descr) cusparseDestroyDnVec(values_descr);
        if (shift_descr) cusparseDestroyDnVec(shift_descr);
        if (values) cudaFree(values);
        if (shift) cudaFree(shift);
        values = nullptr;
        shift = nullptr;
        values_descr = nullptr;
        shift_descr = nullptr;
        columns = rows = -1;
    }

    void ensure(int n, int m) {
        if (columns == n && rows == m && values_descr && shift_descr) return;
        reset();
        try {
            allocate_device(&values, n);
            allocate_device(&shift, m);
            check_cusparse(cusparseCreateDnVec(
                &values_descr, n, values, CUDA_R_64F),
                "create cached fixed values descriptor");
            check_cusparse(cusparseCreateDnVec(
                &shift_descr, m, shift, CUDA_R_64F),
                "create cached fixed shift descriptor");
            columns = n;
            rows = m;
        } catch (...) {
            reset();
            throw;
        }
    }
};
