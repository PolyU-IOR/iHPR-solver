#pragma once
#include "../state/model.cuh"
struct HPRLP_scaling_selection {
    HPRLP_parameters parameters;
    bool extended_rms, preserve_rms_order;
};
// Checks and repairs the owned GPU presolve output before native scaling.
void hprlp_repair_reduced_row_bounds(LP_info_gpu &);
// Same selector used by the native solve and distributed preparation.
HPRLP_scaling_selection hprlp_select_scaling(LP_info_gpu &, const HPRLP_parameters *);
