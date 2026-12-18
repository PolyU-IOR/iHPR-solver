// Included only by src/solver/sieving/col_sieving.cu; never compile separately.
// Private result type and vector comparison kernel for diagnostics.

struct HPRLP_device_vector_compare_result {
    unsigned long long mismatch_count;
    unsigned long long max_abs_bits;
    unsigned long long max_relative_bits;
};

__global__ void compare_vectors_kernel(
    const HPRLP_FLOAT *reference, const HPRLP_FLOAT *candidate,
    std::size_t count, HPRLP_device_vector_compare_result *result) {
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index =
             static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += stride) {
        if (reference[index] == candidate[index]) continue;
        atomicAdd(&result->mismatch_count, 1ULL);
        HPRLP_FLOAT difference = fabs(reference[index] - candidate[index]);
        HPRLP_FLOAT relative = difference /
            fmax(static_cast<HPRLP_FLOAT>(1.0), fabs(reference[index]));
        if (!isfinite(difference)) difference = INFINITY;
        if (!isfinite(relative)) relative = INFINITY;
        atomicMax(
            &result->max_abs_bits,
            static_cast<unsigned long long>(__double_as_longlong(difference)));
        atomicMax(
            &result->max_relative_bits,
            static_cast<unsigned long long>(__double_as_longlong(relative)));
    }
}
