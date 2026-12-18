#ifndef HPRLP_H
#define HPRLP_H

// Internal solver declarations. Legacy LP clients also see these headers.
#include <cstddef>
#include <cstdint>

#include "model.cuh"        // Data structures for LP problems
#include "../scaling/scaling.h"        // Matrix/vector scaling algorithms
#include "../scaling/power_iteration.h"  // Eigenvalue computation
#include "../hpr/iteration/main_iterate.h"   // Core HPR algorithm
#include "utils.h"          // Utility functions
#include "preprocessing/preprocess.h"     // Memory allocation and preprocessing
#include "../../../include/ihpr/lp.h" // Batched shared-A GPU solver

#endif
