// Column sieving translation-unit owner. Functional modules below retain their
// original definition order and private/global linkage. Entry points live with
// their features; this owner keeps shared includes, constants and assembly order.
// See detail/README.md for ownership and invariant boundaries.
// Note row sieving is implemented separately in row_sieving.cu.

#include "col_sieving.cuh"
#include "entry_policy.h"
#include "sieved_lambda.cuh"
#include "pair_observation.cuh"

#include "../../state/solver.hpp"
#include "../../kernels/backends/simple/simple_update_kernels.cuh"
#include "../../kernels/backends/detail/update_device_helpers.cuh"
#include "../../kernels/backends/generic/wide_fused_kernels.cuh"
#include "../../kernels/cuda_check.h"
#include "../../kernels/shared/vector_kernels.cuh"
#include "../../../gpu/memory/compressible_memory.h"
#include "../../state/preprocessing/preprocess.h"
#include "../../state/preprocessing/policies/row_bucket_policy.h"
#include "../graph/graph_batch_policy.h"
#include "../backends/signed_unit_launcher.cuh"
#include "../backends/packed_dictionary_launcher.cuh"
#include "../backends/unit_factorized_launcher.cuh"
#include "../../../common/lp_constants.h"
#include "../graph/solver_cuda_graph.h"
#include "../iteration/main_iterate.h"

#include <cuda_runtime.h>
#include <cusparse.h>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using hprlp::cuda_kernels::detail::project_x_with_bounds;
using hprlp::cuda_kernels::detail::project_y_delta;

namespace {

namespace constants = hprlp::constants;

constexpr int kSievedVectorThreads = 512;
constexpr int kSievedYThreads = 1024;
constexpr int kSievedUnitYThreads = 256;
constexpr int kSievedSignedXThreads = 256;
constexpr int kSievedSignedYThreads = 512;
constexpr int kSievedSignedEmptyBatchMinimumRows = 1000000;
constexpr int kSievedDictionaryEmptyBatchMinimumPercent = 10;
constexpr int kSievedCusparseEmptyBatchMinimumPercent = 50;
constexpr int kSievedParallelDeltaMinimumColumns = 10000;
constexpr int kSievedParallelDeltaMinimumNnz = 30000;
constexpr int kSievedPrecomputedDeltaInputMinimumNnz = 256;

enum class HPRLP_sieved_mode : std::uint8_t {
    None,
    Columns,
    Rows
};

void check_cusparse(cusparseStatus_t status, const char *context) {
    if (status != CUSPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(
            std::string(context) + ": cuSPARSE status " +
            std::to_string(static_cast<int>(status)));
    }
}

// Policy constants, device definitions and allocation primitives.
#include "detail/epoch/options.inc.cu"
#include "../../kernels/sieving/legacy_row.inc.cu"
#include "../../kernels/sieving/column_mask.inc.cu"
#include "../../kernels/sieving/column_support.inc.cu"
#include "../../kernels/sieving/column_update.inc.cu"

#include "detail/storage/allocation.inc.cu"

}  // namespace

// Complete the opaque state at global scope.
#include "detail/state.inc.cu"

namespace {

// Private storage/backend helpers, in dependency order.
#include "detail/diagnostics/stage_timing.inc.cu"
#include "detail/storage/cleanup.inc.cu"
#include "detail/pre_epoch/cleanup.inc.cu"
#include "detail/pre_epoch/row.inc.cu"
#include "../backends/sieved/prepare.inc.cu"
#include "detail/storage/fixed_shift.inc.cu"
#include "../backends/sieved/row_buckets.inc.cu"
#include "detail/storage/wide_csr.inc.cu"
#include "detail/storage/build.inc.cu"
#include "detail/storage/unified_support.inc.cu"

#include "detail/storage/delta.inc.cu"
#include "../backends/sieved/updates.inc.cu"
#include "../backends/sieved/autotune.inc.cu"
#include "../backends/sieved/graphs.inc.cu"
#include "detail/diagnostics/profile.inc.cu"
}  // namespace

// External entry points, grouped with the feature they implement.
#include "detail/storage/lifetime.inc.cu"
#include "detail/epoch/lifecycle.inc.cu"
#include "detail/diagnostics/metric_fixture.inc.cu"
#include "detail/epoch/mask_refresh.inc.cu"
#include "detail/storage/state_transfer.inc.cu"
#include "detail/epoch/admission.inc.cu"
#include "../backends/sieved/launch.inc.cu"
#include "detail/epoch/metric.inc.cu"
#include "detail/diagnostics/results.inc.cu"
