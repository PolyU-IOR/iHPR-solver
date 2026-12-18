#ifndef HPRLP_ROW_SPARSIFY_KERNELS_CUH
#define HPRLP_ROW_SPARSIFY_KERNELS_CUH
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
namespace hprlp { namespace row_sparsify {
struct Candidate { int row, parent; double rhs, parent_rhs; };
struct Decision { std::int64_t nnz; double rhs; int alpha, valid; };
cudaError_t validate_pairs_gpu(int count, int columns, const Candidate*, const std::int64_t*,
                             const int*, const double*, Decision*);
cudaError_t scan_lengths_gpu(int count, const std::int64_t* lengths,
                            std::int64_t* offsets, void* temporary, std::size_t& bytes);
cudaError_t materialize_gpu(int rows, int count, const Candidate*, const Decision*,
                           const int* parents, const std::int64_t* old_offsets,
                           const int* old_columns, const double* old_values,
                           const std::int64_t* new_offsets, int* new_columns,
                           double* new_values);
cudaError_t restore_dual_gpu(int count, const int* rows, const int* parents,
                            const int* alpha, const double* input, double* output);
}}
#endif
