#ifndef HPRLP_PAIR_OBSERVATION_CUH
#define HPRLP_PAIR_OBSERVATION_CUH

#include "../../state/model.cuh"

void hprlp_initialize_pair_observation(HPRLP_workspace_gpu *ws);
void hprlp_free_pair_observation(HPRLP_workspace_gpu *ws);
// Capture only the final pair of a graph batch: host observations cannot
// occur inside a batch. These enqueue operations and are graph-capturable.
void hprlp_snapshot_pair_input(HPRLP_workspace_gpu *ws);
void hprlp_snapshot_pair_factors(HPRLP_workspace_gpu *ws);
HPRLP_FLOAT *hprlp_pair_input_x(HPRLP_workspace_gpu *ws);
HPRLP_FLOAT *hprlp_pair_input_y(HPRLP_workspace_gpu *ws);
// Reevaluate the final pair's output without advancing or changing accepted
// iterates, anchors, metric, factors or mask. A null mask means a full pair.
void hprlp_materialize_pair_output(
    HPRLP_workspace_gpu *ws, const std::uint8_t *fixed_mask = nullptr);

#endif
