#include "gpu_presolver_copy.h"

#include <algorithm>

namespace {
template<class Destination, class Source>
__global__ void convert_indices(Destination* destination, const Source* source,
                                std::size_t count) {
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += std::size_t(gridDim.x) * blockDim.x) {
        destination[i] = static_cast<Destination>(source[i]);
    }
}

template<class Destination, class Source>
cudaError_t convert(Destination* destination, const Source* source, std::size_t count) {
    if (!count) return cudaSuccess;
    const int blocks = static_cast<int>(std::min<std::size_t>(65535, (count - 1) / 256 + 1));
    convert_indices<<<blocks, 256>>>(destination, source, count);
    return cudaGetLastError();
}
}  // namespace

cudaError_t hprlp_presolve_copy_offsets(void* destination, bool destination_wide,
                                      const void* source, bool source_wide,
                                      std::size_t count) {
    if (!count) return cudaSuccess;
    if (destination_wide == source_wide) {
        return cudaMemcpy(destination, source,
                          count * (source_wide ? sizeof(std::int64_t) : sizeof(std::int32_t)),
                          cudaMemcpyDeviceToDevice);
    }
    if (destination_wide) {
        return convert(static_cast<std::int64_t*>(destination),
                       static_cast<const std::int32_t*>(source), count);
    }
    return convert(static_cast<std::int32_t*>(destination),
                   static_cast<const std::int64_t*>(source), count);
}

cudaError_t hprlp_presolve_widen_indices(std::int64_t* destination,
                                       const std::int32_t* source,
                                       std::size_t count) {
    return convert(destination, source, count);
}
