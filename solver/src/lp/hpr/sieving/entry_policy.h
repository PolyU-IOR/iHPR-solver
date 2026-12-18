#ifndef HPRLP_SIEVING_ENTRY_POLICY_H
#define HPRLP_SIEVING_ENTRY_POLICY_H
#include <cmath>

// Dimension ratio, not NNZ: strictly less than five percent. The widened
// product is exact for all supported int dimensions, including zero support.
inline bool hprlp_sieving_small_support(int retained, int total) {
    return total > 0 && retained >= 0 && retained <= total &&
           20LL * retained < total;
}
inline bool hprlp_sieving_entry_allowed(double residual, int retained,
                                       int total, double threshold = 1e-2) {
    return std::isfinite(residual) && residual >= 0.0 &&
           total > 0 && retained >= 0 && retained <= total &&
           (residual < threshold || hprlp_sieving_small_support(retained, total));
}
#endif
