#include "../../../src/common/lp_constants.h"
#include "../../../src/lp/hpr/restart/restart_control.h"
#include "../../../src/lp/state/model.cuh"
#include "../../../src/gpu/memory/compressible_memory.h"
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace defaults = hprlp::constants;
static_assert(defaults::DEFAULT_ENABLE_COMPRESSIBLE_MEMORY);
static_assert(defaults::DEFAULT_USE_ROW_SIEVING);
static_assert(defaults::DEFAULT_USE_ROW_COMPRESSED_AUTOTUNE);
static_assert(defaults::DEFAULT_USE_SIEVED_COMPRESSED_AUTOTUNE);
static_assert(defaults::DEFAULT_DEFER_SIEVED_EMPTY_ROWS_TO_CHECK);
static_assert(defaults::DEFAULT_USE_SIEVED_NONEMPTY_CUSPARSE);
static_assert(defaults::DEFAULT_SIEVED_RESET_MASK_ON_RESTART);
static_assert(defaults::DEFAULT_SIEVED_RESTART_MASK_MIN_RECOVERY == 0.25);
static_assert(defaults::DEFAULT_SIEVED_RESTART_MASK_MIN_SAVED_COLUMNS == 25000);
static_assert(defaults::DEFAULT_SIEVED_RESTART_MASK_MIN_CURRENT_COLUMNS == 95000);
static_assert(defaults::DEFAULT_CR_DEGREE_GROUP_ROWS && defaults::DEFAULT_CR_EXTREME_ROWS);

int main() {
    const HPRLP_parameters parameters{};
    static_assert(!HPRLP_SIGMA_REBALANCE_ENABLED);
    if (!parameters.enable_progress_control || !parameters.enable_phase2_control ||
        !parameters.use_sieved_matrix || !parameters.use_sieved_lambda)
        throw std::runtime_error("other progress/sieving defaults must remain enabled");
    if (HPRLP_parameters{}.sieved_lambda_activation_tol != 1e-3)
        throw std::runtime_error("sieved lambda activation default");
    // Environment changes are confined to this test process; no GPU is needed.
    hprlp_set_compressible_memory_mode(HPRLP_COMPRESSIBLE_MEMORY_FROM_ENVIRONMENT);
    unsetenv("HPRLP_DISABLE_COMPRESSIBLE_MEMORY");
    unsetenv("HPRLP_ENABLE_COMPRESSIBLE_MEMORY");
    if (!hprlp_compressible_memory_requested()) throw std::runtime_error("unset default");
    setenv("HPRLP_ENABLE_COMPRESSIBLE_MEMORY", "0", 1);
    if (hprlp_compressible_memory_requested()) throw std::runtime_error("disable override");
    setenv("HPRLP_ENABLE_COMPRESSIBLE_MEMORY", "1", 1);
    if (!hprlp_compressible_memory_requested()) throw std::runtime_error("enable override");
    setenv("HPRLP_DISABLE_COMPRESSIBLE_MEMORY", "1", 1);
    if (hprlp_compressible_memory_requested()) throw std::runtime_error("disable precedence");
    hprlp_set_compressible_memory_mode(HPRLP_COMPRESSIBLE_MEMORY_ENABLED);
    if (!hprlp_compressible_memory_requested()) throw std::runtime_error("explicit policy");
    hprlp_set_compressible_memory_mode(HPRLP_COMPRESSIBLE_MEMORY_DISABLED);
    if (hprlp_compressible_memory_requested()) throw std::runtime_error("disabled policy");
    std::cout << "runtime_defaults_test: PASS\n";
}
