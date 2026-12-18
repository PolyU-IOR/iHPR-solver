#ifndef HPRLP_GPU_PRESOLVER_INTEGRATION_H
#define HPRLP_GPU_PRESOLVER_INTEGRATION_H

#include "../state/solver.hpp"
#include "../../reporting/lp/solver_output.h"

#include <chrono>
#include <cstddef>

struct HPRLP_solution_summary;
namespace hprlp { namespace row_sparsify {struct Validation;} }

// Reduced is the only successful handoff. A terminal mathematical status is
// distinct from an execution failure; callers must not retry terminal models.
enum class HprlpGpuPresolveStatus { Failed, Reduced, Infeasible, Optimal, Unbounded };
struct HprlpGpuPresolveTerminal {
    HPRLP_results result{};
    HPRLP_solution_summary summary;
};

// Both embedded offset ABIs are available in every GPU-presolver build.
bool embedded_gpu_presolver_supports_wide();
// Zero for invalid input; selection uses original nnz, not offset storage width.
int embedded_gpu_presolver_index_bits(const LP_info_cpu *model);

bool run_embedded_gpu_presolve(const LP_info_cpu *model,
                               const HPRLP_parameters *param,
                               LP_info_cpu *reduced_model,
                               void **presolver_handle_out,
                               HPRLP_FLOAT *presolve_time_out,
                               HPRLP_FLOAT *folding_time_out,
                               HprlpGpuPresolveStatus *status_out = nullptr,
                               HprlpGpuPresolveTerminal *terminal_out = nullptr);

// With defer_device_preparation=true, upload CSR/vectors first and complete
// column access after the Startup row/Poisson prefix. That prefix may evict
// the original GPU input early; keep model alive and unchanged through
// postsolve or handle destruction. first_device_ready_out then excludes only
// the initial CSR/vector upload, not the deferred transpose.
bool run_embedded_gpu_presolve_device(const LP_info_cpu *model,
                                      const HPRLP_parameters *param,
                                      LP_info_gpu *reduced_model,
                                      void **presolver_handle_out,
                                      HPRLP_FLOAT *presolve_time_out,
                                      HPRLP_FLOAT *folding_time_out,
                                      std::chrono::steady_clock::time_point
                                          *first_device_ready_out,
                                      bool defer_device_preparation = false,
                                      bool *poisson_applied_out = nullptr,
                                      HprlpGpuPresolveStatus *status_out = nullptr,
                                      HprlpGpuPresolveTerminal *terminal_out = nullptr);

bool apply_embedded_gpu_postsolve(HPRLP_results *result,
                                  void *presolver_handle,
                                  int original_m,
                                  int original_n);

// Release the original GPU upload after an independent basis/handoff exists;
// idempotent when the CSR-only Startup prefix already released it. There is
// no D2H backup. The same CPU input used for presolve must stay alive and
// unchanged until postsolve or handle destruction. Postsolve reloads CSR only
// after a row transform; other recovery paths also rebuild its transpose.
std::size_t evict_embedded_gpu_presolve_original(void *presolver_handle,
                                                const LP_info_cpu *original_model);

bool gpu_postsolve_and_validate_original_kkt(HPRLP_results *result,
                                             const LP_info_cpu *original_model,
                                             void *presolver_handle,
                                             const HPRLP_parameters *param,
                                             HPRLP_solution_summary *summary_out);

// Raw GPU KKT on the already-restored original model, independent of row hits,
// avoiding a second original-matrix upload and any CPU coefficient scan.
// Terminal operation: an evicted row-hit path consumes its recovery state
// before reloading original CSR. Afterwards only destroy the presolver handle;
// do not replay another candidate through it. Standalone postsolve is reusable.
bool gpu_postsolve_and_validate_device_kkt(HPRLP_results*,const LP_info_cpu*,void*,
                                           const HPRLP_parameters*,hprlp::row_sparsify::Validation*);

void free_embedded_gpu_presolver(void *presolver_handle);

#endif
