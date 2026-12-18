// Included only by src/solver/sieving/col_sieving.cu; never compile separately.
// Nonempty-row selection metadata kernels.

__global__ void mark_nonempty_row_flags_kernel(
    const int *row_ptr, int *flags, int row_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < row_count) {
        flags[row] = row_ptr[row] != row_ptr[row + 1] ? 1 : 0;
    }
}

__global__ void finalize_nonempty_row_count_kernel(
    const int *flags, const int *prefix, int row_count, int *count) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *count = row_count > 0
            ? prefix[row_count - 1] + flags[row_count - 1] : 0;
    }
}

__global__ void scatter_nonempty_row_metadata_kernel(
    const int *row_ptr, const int *flags, const int *prefix,
    int *original_to_nonempty, int *nonempty_to_original,
    int *nonempty_row_ptr, int row_count, int nonzero_count,
    int nonempty_count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < row_count) {
        if (flags[row] != 0) {
            const int sieved = prefix[row];
            original_to_nonempty[row] = sieved;
            nonempty_row_ptr[sieved] = row_ptr[row];
            if (nonempty_to_original != nullptr) {
                nonempty_to_original[sieved] = row;
            }
        } else {
            original_to_nonempty[row] = -1;
        }
    }
    if (row == 0) {
        nonempty_row_ptr[nonempty_count] = nonzero_count;
    }
}
