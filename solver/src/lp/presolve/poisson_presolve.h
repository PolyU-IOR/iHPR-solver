#pragma once
#include "../state/solver.hpp"
#include <memory>

namespace hprlp { namespace poisson {
struct State;
// Native GPU strategy called inside Startup, after row sparsification. A null
// state leaves output empty and means continue the ordinary presolver.
std::shared_ptr<State> presolve(const LP_info_gpu* original, LP_info_gpu* output);
// Device-only inverse into caller-owned, original-sized output arrays. Throws
// on failure; inputs remain unchanged and may not alias outputs.
void postsolve_device(const State&, const LP_info_gpu* original,
                      const double* xr, const double* yr, const double* zr,
                      double* x, double* y, double* z);
// Transactional replacement of host-owned result vectors. Numerical recovery
// runs on GPU; the adapter subsequently validates the retained raw matrix.
bool postsolve(const State&, const LP_info_gpu* original, HPRLP_results*);
}}
