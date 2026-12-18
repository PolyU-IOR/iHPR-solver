#pragma once
#include "../../gpu/memory/compressible_memory.h"
#include "../state/model.cuh"

// Shared native/distributed policy; the solve owner supplies effective sieving.
class HPRLP_compressible_memory_mode_guard {
public:
    explicit HPRLP_compressible_memory_mode_guard(
            HPRLP_compressible_memory_mode mode)
        : previous_(hprlp_get_compressible_memory_mode()) {
        hprlp_set_compressible_memory_mode(mode);
    }

    ~HPRLP_compressible_memory_mode_guard() {
        hprlp_set_compressible_memory_mode(previous_);
    }

    HPRLP_compressible_memory_mode_guard(
        const HPRLP_compressible_memory_mode_guard &) = delete;
    HPRLP_compressible_memory_mode_guard &operator=(
        const HPRLP_compressible_memory_mode_guard &) = delete;

private:
    HPRLP_compressible_memory_mode previous_;
};

inline HPRLP_compressible_memory_mode hprlp_compression_mode(
        const HPRLP_parameters &parameters) {
    if (!parameters.auto_sieved_compression_policy) {
        return HPRLP_COMPRESSIBLE_MEMORY_FROM_ENVIRONMENT;
    }
    return parameters.use_sieved_matrix
        ? HPRLP_COMPRESSIBLE_MEMORY_DISABLED
        : HPRLP_COMPRESSIBLE_MEMORY_ENABLED;
}

inline constexpr int HPRLP_AUTO_SIEVED_MIN_COLUMNS = 2000000;
inline constexpr int HPRLP_AUTO_SIEVED_COLUMN_ROW_RATIO = 2;
inline bool hprlp_auto_policy_uses_sieved_matrix(int rows, int columns) {
    return static_cast<long long>(columns) > HPRLP_AUTO_SIEVED_MIN_COLUMNS &&
           static_cast<long long>(columns) > 1LL * HPRLP_AUTO_SIEVED_COLUMN_ROW_RATIO * rows;
}
