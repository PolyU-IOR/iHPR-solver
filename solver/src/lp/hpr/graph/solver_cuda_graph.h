#ifndef HPRLP_INTERNAL_SOLVER_CUDA_GRAPH_H
#define HPRLP_INTERNAL_SOLVER_CUDA_GRAPH_H

#include "../../state/model.cuh"

bool hprlp_instantiate_graph_if_capacity(cudaGraphExec_t* executable,cudaGraph_t graph,const char* kind);
void rebuild_cuda_graph(HPRLP_workspace_gpu *workspace);
void launch_check_cuda_graph(HPRLP_workspace_gpu *workspace);
int launch_normal_cuda_graph_or_direct(HPRLP_workspace_gpu *workspace, bool batch);
void update_unit_coltile_backend_from_zero_density(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    int completed_iteration);

#endif
