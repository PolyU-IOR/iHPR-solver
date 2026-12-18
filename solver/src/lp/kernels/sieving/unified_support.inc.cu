// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Private gather/offset kernels used by the owning sieved-matrix engine.

__global__ void unified_add_first_length_offset_kernel(int *lengths, int offset) {
    if (blockIdx.x == 0 && threadIdx.x == 0) lengths[0] += offset;
}

__global__ void gather_unified_dynamic_kernel(
    HPRLP_FLOAT *x, HPRLP_FLOAT *x_bar, HPRLP_FLOAT *x_hat,
    const HPRLP_FLOAT *full_x, const HPRLP_FLOAT *full_x_bar,
    const HPRLP_FLOAT *full_x_hat, const int *mapping, int count) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    const int original = mapping[j];
    x[j] = full_x[original];
    x_bar[j] = full_x_bar[original];
    x_hat[j] = full_x_hat[original];
}

__global__ void gather_unified_metadata_kernel(
    HPRLP_FLOAT *lower, HPRLP_FLOAT *upper, HPRLP_FLOAT *objective,
    HPRLP_FLOAT *anchor, std::uint8_t *bound_type,
    const HPRLP_FLOAT *full_lower, const HPRLP_FLOAT *full_upper,
    const HPRLP_FLOAT *full_objective, const HPRLP_FLOAT *full_anchor,
    const std::uint8_t *full_bound_type, const int *mapping,
    int begin, int count) {
    const int j = begin + blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    const int original = mapping[j];
    lower[j] = full_lower[original];
    upper[j] = full_upper[original];
    objective[j] = full_objective[original];
    anchor[j] = full_anchor[original];
    bound_type[j] = full_bound_type[original];
}
