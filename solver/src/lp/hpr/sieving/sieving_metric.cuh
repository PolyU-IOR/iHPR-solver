#ifndef HPRLP_SIEVING_METRIC_CUH
#define HPRLP_SIEVING_METRIC_CUH

#include "../../state/model.cuh"

struct HPRLP_sieving_metric_state;

// Call after scaling. A and AT must be the canonical, mutually transposed CSR
// matrices and must remain unchanged until destroy. Only private scratch is
// allocated; none of the solver's numerical vectors or library handles change.
HPRLP_sieving_metric_state *hprlp_sieving_metric_create(
    const HPRLP_workspace_gpu *workspace);
void hprlp_sieving_metric_destroy(HPRLP_sieving_metric_state *state);

// Bounds are on the SQUARED spectral norm. Row/column absolute sums and their
// product use upward rounding on the GPU. The full bound is cached. An exactly
// zero full operator uses 1 so the global iteration metric stays positive.
// These calls synchronize workspace->stream and return NaN on any failure.
HPRLP_FLOAT hprlp_sieving_metric_global_bound(
    HPRLP_sieving_metric_state *state, const HPRLP_workspace_gpu *workspace);

// B contains precisely columns with mask == HPRLP_XBAR_INTERIOR (3).
// AT_LOWER (1) and AT_UPPER (2) omit a column; every other value is invalid.
// A zero B returns 0. The result is capped by the certified full bound.
HPRLP_FLOAT hprlp_sieving_metric_masked_bound(
    HPRLP_sieving_metric_state *state, const HPRLP_workspace_gpu *workspace,
    const std::uint8_t *mask);

// rho is the Note's SIEVED weight, with 0 <= rho < 1.
// Select an upward-rounded value in
// [max(previous, (1-rho)*global + rho*sieved_bound), global].
// previous == 0 selects the first value in an epoch. An unchanged bound/rho
// gives the same value; callers must reuse lambda when the free set is unchanged.
// Invalid inputs return false and set *selected to NaN when it is non-null.
bool hprlp_sieving_metric_select_lambda(
    HPRLP_FLOAT global, HPRLP_FLOAT sieved_bound, HPRLP_FLOAT rho,
    HPRLP_FLOAT previous, HPRLP_FLOAT *selected);

// Last failure, or an empty string after success. The returned storage belongs
// to state. nullptr reports an invalid/unallocated state.
const char *hprlp_sieving_metric_error(const HPRLP_sieving_metric_state *state);

#endif
