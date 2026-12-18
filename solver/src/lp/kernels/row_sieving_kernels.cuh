#ifndef HPRLP_ROW_SIEVING_KERNELS_CUH
#define HPRLP_ROW_SIEVING_KERNELS_CUH
#include "../state/model.cuh"

// These launchers own only concrete GPU work; admission/lifetime is solver-owned.
// If lower/upper are supplied, values are full A*x_hat and eligibility is
// membership in the row box, before the same normal Y. Otherwise use y_bar==0.
// Counts: all eligible dropped NNZ, cached eligible dropped NNZ, all-candidate
// retained rows, conservative retained rows. The caller zeroes four uint64s.
void hprlp_row_count_candidates(const sparseMatrix *source,
    const std::uint8_t *physical_mask, const HPRLP_FLOAT *y_bar,
    const HPRLP_FLOAT *anchor, unsigned long long *counts, cudaStream_t stream,
    const HPRLP_FLOAT *lower = nullptr, const HPRLP_FLOAT *upper = nullptr);
void hprlp_row_select(std::uint8_t *mask, const std::uint8_t *physical_mask,
    const HPRLP_FLOAT *y_bar, const HPRLP_FLOAT *anchor,
    int *flags, int *changes, int m, bool first, bool all_candidates,
    cudaStream_t stream, const HPRLP_FLOAT *lower = nullptr,
    const HPRLP_FLOAT *upper = nullptr);
// changes[0/1] count additions/removals against the physical support.
void hprlp_row_mark_additions(const std::uint8_t *mask,
    const std::uint8_t *physical_mask, int *flags, int m, cudaStream_t stream);
void hprlp_row_scatter_indices(const int *flags, const int *offsets,
    int *indices, int m, int base, cudaStream_t stream);
void hprlp_row_lengths(const sparseMatrix *source, const int *indices,
    std::int64_t *lengths, int rows, cudaStream_t stream);
void hprlp_row_add_offset(std::int64_t *offsets, int count,
    std::int64_t base, cudaStream_t stream);
void hprlp_row_narrow_offsets(const std::int64_t *input, int *output,
    int count, cudaStream_t stream);
void hprlp_row_copy_csr(const sparseMatrix *source, const int *indices,
    sparseMatrix *output, int begin, cudaStream_t stream);
void hprlp_row_gather_y(const HPRLP_FLOAT *y, const int *indices,
    HPRLP_FLOAT *sieved, int retained, cudaStream_t stream);
void hprlp_row_update_x(HPRLP_workspace_gpu *workspace,
    const HPRLP_FLOAT *retained_aty);
void hprlp_row_update_y(HPRLP_workspace_gpu *workspace,
    const int *indices, const HPRLP_FLOAT *retained_ax,
    HPRLP_FLOAT *sieved_y, int retained);
#endif
