#ifndef HPRLP_SIEVING_DISPATCH_KERNELS_CUH
#define HPRLP_SIEVING_DISPATCH_KERNELS_CUH

#include <cuda_runtime.h>
#include <cstdint>

// Caller clears four uint counters: free columns, changed column membership,
// retained rows, changed row membership. One atomic add per block/counter;
// no per-coordinate atomics or temporary reduction allocation.
void hprlp_count_sieving_column_candidates(
    std::uint8_t *previous, const double *projected, const double *lower,
    const double *upper, unsigned int *counts, int n, bool first,
    cudaStream_t stream);
void hprlp_count_sieving_row_candidates(
    std::uint8_t *previous, const double *projected,
    unsigned int *counts, int m, bool first, cudaStream_t stream);

#endif
