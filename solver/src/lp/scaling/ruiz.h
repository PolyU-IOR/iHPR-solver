#ifndef HPRLP_RUIZ_SCALING_H
#define HPRLP_RUIZ_SCALING_H
#include "../state/model.cuh"

namespace hprlp {
// Scoped to a Ruiz pass: CSR structure must remain unchanged while alive.
class RuizMatrixScaling {
    const sparseMatrix* matrix_;
    int* long_rows_ = nullptr;
    int long_count_ = 0;
public:
    explicit RuizMatrixScaling(const sparseMatrix* matrix);
    ~RuizMatrixScaling() noexcept;
    RuizMatrixScaling(const RuizMatrixScaling&) = delete;
    RuizMatrixScaling& operator=(const RuizMatrixScaling&) = delete;
    void max_norm(HPRLP_FLOAT* result) const;
    void divide_rows(HPRLP_FLOAT* scale) const;
    void divide_columns(HPRLP_FLOAT* scale) const;
};
}
#endif
