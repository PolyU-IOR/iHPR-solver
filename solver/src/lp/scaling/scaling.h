#ifndef HPRLP_SCALING_H
#define HPRLP_SCALING_H

#include "../state/utils.h"
#include "../state/model.cuh"

void scaling(LP_info_gpu *lp_info_gpu, Scaling_info* scaling_info, const HPRLP_parameters *param, cublasHandle_t cublasHandle, bool use_extended_rms = false);

// Internal compatibility path for the frozen stencil detector.
void scaling(LP_info_gpu *lp_info_gpu, Scaling_info* scaling_info, const HPRLP_parameters *param, cublasHandle_t cublasHandle, bool use_extended_rms, bool preserve_rms_order);

void free_scaling_info(Scaling_info *scaling_info);

#endif