// Included by src/solver/sieving/col_sieving.cu; not a separate build target.
// Device-vector comparison helper for opt-in backend diagnostics.

#include "../../../../kernels/sieving/vector_compare.inc.cu"
HPRLP_FLOAT hprlp_nonnegative_double_from_bits(
    unsigned long long bits) {
    HPRLP_FLOAT value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

HPRLP_device_vector_compare_result compare_vectors_gpu(
    const HPRLP_FLOAT *reference, const HPRLP_FLOAT *candidate,
    std::size_t count, cudaStream_t stream) {
    HPRLP_device_vector_compare_result *device_result = nullptr;
    allocate_device(&device_result, 1);
    CUDA_CHECK(cudaMemsetAsync(
        device_result, 0, sizeof(*device_result), stream));
    if (count > 0) {
        constexpr int threads = 256;
        const std::size_t required = (count + threads - 1) / threads;
        const int blocks = static_cast<int>(
            required < 4096 ? required : 4096);
        compare_vectors_kernel<<<blocks, threads, 0, stream>>>(
            reference, candidate, count, device_result);
        CUDA_CHECK(cudaGetLastError());
    }
    HPRLP_device_vector_compare_result host_result{};
    CUDA_CHECK(cudaMemcpyAsync(
        &host_result, device_result, sizeof(host_result),
        cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(device_result);
    return host_result;
}
