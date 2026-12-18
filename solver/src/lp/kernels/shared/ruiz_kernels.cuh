#ifndef HPRLP_RUIZ_KERNELS_CUH
#define HPRLP_RUIZ_KERNELS_CUH
#include "../../state/model.cuh"

namespace hprlp {
constexpr int kRuizLongRowThreshold = 256;
// A null rows argument performs the count-only pass. Counter starts at zero.
void ruiz_find_long_rows(const sparseMatrix* A, int* rows, int* count);
void ruiz_long_row_max_norm(const sparseMatrix* A, const int* rows, int count,
                          HPRLP_FLOAT* result);
void ruiz_long_row_divide(const sparseMatrix* A, const int* rows, int count,
                        const HPRLP_FLOAT* scale);
void ruiz_column_divide(const sparseMatrix* A, const HPRLP_FLOAT* scale);
}
#endif
