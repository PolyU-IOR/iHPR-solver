#ifndef HPRLP_RMS_POLICY_H
#define HPRLP_RMS_POLICY_H
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace hprlp { namespace rms {
inline bool virtual_dimensions_supported(int m, int n) noexcept {
    return m >= 0 && n >= 0 &&
        static_cast<std::int64_t>(m) + n + 1 <= std::numeric_limits<int>::max();
}
inline int checked_virtual_size(int m, int n) {
    if (!virtual_dimensions_supported(m, n))
        throw std::overflow_error("Extended RMS requires m+n+1 <= INT_MAX");
    return static_cast<int>(static_cast<std::int64_t>(m) + n + 1);
}
inline int launch_blocks(int count, int threads) noexcept {
    const std::int64_t blocks = (static_cast<std::int64_t>(count) + threads - 1) / threads;
    return static_cast<int>(blocks > 0 ? blocks : 1);
}
}}
#endif
