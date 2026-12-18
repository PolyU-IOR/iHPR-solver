// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Private gather/offset kernels used by the owning sieved-matrix engine.

__global__ void gather_wide_sieved_row_bound_type_kernel(
    std::uint8_t *sieved, const std::uint8_t *full,
    const int *active_to_original, int count) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < count) sieved[row] = full[active_to_original[row]];
}
