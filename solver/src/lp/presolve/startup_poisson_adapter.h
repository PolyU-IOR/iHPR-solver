#pragma once
#include "gpu_preprocessor/lp/presolve/presolve_structs.hpp"
#include <memory>

// Private, offset-ABI-specific adapter. Include only in translation units
// configured with gpu_presolver_variant_config.h; never expose vendor types
// through the public HPRLP ABI.
namespace HPRLP_GPU_PRESOLVE_VARIANT {
std::shared_ptr<gpu_preprocessor::lp::presolve::StartupPoissonReduction>
run_startup_poisson(const gpu_preprocessor::lp::presolve::LPInfoGpu& input);
}
