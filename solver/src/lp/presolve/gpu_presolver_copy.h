#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

// The caller certifies representability before narrowing reduced CSR offsets.
// Copies/conversions stay on stream 0 with the presolver and solver handoff.
cudaError_t hprlp_presolve_copy_offsets(void* destination, bool destination_wide,
                                      const void* source, bool source_wide,
                                      std::size_t count);
cudaError_t hprlp_presolve_widen_indices(std::int64_t* destination,
                                       const std::int32_t* source,
                                       std::size_t count);
