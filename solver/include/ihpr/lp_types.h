#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

// Host model, options and owning outputs. Device workspace is private.
// Type definitions
#define HPRLP_FLOAT double

enum HPRLP_presolve_backend {
    HPRLP_PRESOLVER_PSLP = 0,
    HPRLP_PRESOLVER_GPU = 1,
    HPRLP_PRESOLVER_NONE = 2
};
// struct of CSR matrix
// We need these values for constructing CUDA CSR sparse matrix through "cusparseCreateCsr".
struct sparseMatrix {
    int row, col;
    std::int64_t numElements;
    int *colIndex;
    std::int64_t *colIndex64;
    int *rowPtr;
    // Exactly one row-offset array is present. Small models retain int32.
    // Large host models use rowPtr64 with int32 column IDs. Device CSR uses
    // 64/32 for CUDA 13.3+ scalar SpMVOp and 64/64 for batched SpMM or
    // older cuSPARSE scalar SpMV.
    std::int64_t *rowPtr64;
    HPRLP_FLOAT *value;
};

inline bool hprlp_sparse_has_64bit_offsets(const sparseMatrix *matrix) {
    return matrix != nullptr && matrix->rowPtr64 != nullptr;
}

inline const void *hprlp_sparse_row_offsets(const sparseMatrix *matrix) {
    return hprlp_sparse_has_64bit_offsets(matrix)
        ? static_cast<const void *>(matrix->rowPtr64)
        : static_cast<const void *>(matrix->rowPtr);
}

inline void *hprlp_sparse_row_offsets(sparseMatrix *matrix) {
    return hprlp_sparse_has_64bit_offsets(matrix)
        ? static_cast<void *>(matrix->rowPtr64)
        : static_cast<void *>(matrix->rowPtr);
}

inline bool hprlp_sparse_has_64bit_column_indices(
        const sparseMatrix *matrix) {
    return matrix != nullptr && matrix->colIndex64 != nullptr;
}

inline const void *hprlp_sparse_column_indices(const sparseMatrix *matrix) {
    return hprlp_sparse_has_64bit_column_indices(matrix)
        ? static_cast<const void *>(matrix->colIndex64)
        : static_cast<const void *>(matrix->colIndex);
}

inline void *hprlp_sparse_column_indices(sparseMatrix *matrix) {
    return hprlp_sparse_has_64bit_column_indices(matrix)
        ? static_cast<void *>(matrix->colIndex64)
        : static_cast<void *>(matrix->colIndex);
}
// struct for parameters
struct HPRLP_parameters {
    int max_iter = INT32_MAX;
    HPRLP_FLOAT stop_tol = 1e-6;
    HPRLP_FLOAT time_limit = 1000.0;
    int device_number = 0;
    int check_iter = 150;
    bool CUSPARSE_spmv = false;
    bool autotune_verbose = false;

    bool enable_progress_monitor = true;
    bool enable_progress_control = true;
    bool enable_phase2_control = true;
    bool reserved_control = false; // Reserved for ABI compatibility; ignored.
    bool use_progress_restart_guard = false;
    int restart_cooldown_checks = 0;
    bool debug_restart = false;
    bool debug_sigma = false;
    HPRLP_FLOAT fixed_sigma =
        std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();

    /* ----------Scaling Controllers---------- */
    bool use_CR_scaling = true;
    bool use_Ruiz_scaling = true;
    bool use_Pock_Chambolle_scaling = true;
    bool use_bc_scaling = true;
    bool use_presolve = true;
    bool enable_gpu_folding = true;
    HPRLP_presolve_backend presolver = HPRLP_PRESOLVER_GPU;
    bool use_sieved_matrix = true;
    // Blend the sieved spectrum with the global parameter within a restart epoch.
    bool use_sieved_lambda = true;
    // Note Algorithm 3.1: sieved-spectrum weight in (1-rho)*global + rho*sieved, [0, 1).
    HPRLP_FLOAT sieved_lambda_rho = 0.95;
    // Minimum raw spectral decrease, 1 - sieved/global, before first engagement.
    HPRLP_FLOAT sieved_lambda_min_drop = 0.3;
    // Fresh primal/dual residuals and absolute gap must be below this to enter.
    HPRLP_FLOAT sieved_lambda_activation_tol = 1e-3;
    bool auto_sieved_compression_policy = false;

    // Keep logs concise unless detailed diagnostics are explicitly requested.
    // CLI frontends track explicit options for the default quiet logs.
    bool print_debug_info = false;
    std::uint64_t specified_parameter_mask = 0;
};

enum HPRLP_parameter_print_bit : std::uint64_t {
    HPRLP_PARAM_MAX_ITER = 1ULL << 0,
    HPRLP_PARAM_STOP_TOL = 1ULL << 1,
    HPRLP_PARAM_TIME_LIMIT = 1ULL << 2,
    HPRLP_PARAM_DEVICE = 1ULL << 3,
    HPRLP_PARAM_CHECK_ITER = 1ULL << 4,
    HPRLP_PARAM_CUSPARSE_SPMV = 1ULL << 5,
    HPRLP_PARAM_AUTOTUNE_VERBOSE = 1ULL << 6,
    HPRLP_PARAM_PROGRESS_MONITOR = 1ULL << 7,
    HPRLP_PARAM_PROGRESS_CONTROL = 1ULL << 8,
    HPRLP_PARAM_RESTART_GUARD = 1ULL << 10,
    HPRLP_PARAM_RESTART_COOLDOWN = 1ULL << 11,
    HPRLP_PARAM_DEBUG_RESTART = 1ULL << 12,
    HPRLP_PARAM_DEBUG_SIGMA = 1ULL << 13,
    HPRLP_PARAM_FIXED_SIGMA = 1ULL << 14,
    HPRLP_PARAM_CR_SCALING = 1ULL << 15,
    HPRLP_PARAM_RUIZ_SCALING = 1ULL << 16,
    HPRLP_PARAM_POCK_SCALING = 1ULL << 17,
    HPRLP_PARAM_BC_SCALING = 1ULL << 18,
    HPRLP_PARAM_PRESOLVER = 1ULL << 19,
    HPRLP_PARAM_GPU_FOLDING = 1ULL << 20,
    HPRLP_PARAM_SIEVED_MATRIX = 1ULL << 21,
    HPRLP_PARAM_AUTO_MEMORY_POLICY = 1ULL << 22,
    HPRLP_PARAM_PRINT_DEBUG_INFO = 1ULL << 23,
    HPRLP_PARAM_PHASE2_CONTROL = 1ULL << 24,
};


// Timing breakdown for a single HPRLP solve.
struct HPRLP_time {
    HPRLP_FLOAT total_time = 0.0;
    HPRLP_FLOAT presolve_time = 0.0;
    HPRLP_FLOAT setup_time = 0.0;
    HPRLP_FLOAT scaling_time = 0.0;
    HPRLP_FLOAT analyze_time = 0.0;
    HPRLP_FLOAT power_iteration_time = 0.0;
    HPRLP_FLOAT solve_time = 0.0;
};


// struct for output
struct HPRLP_results {
    HPRLP_FLOAT residuals;
    HPRLP_FLOAT primal_obj;
    HPRLP_FLOAT gap;

    HPRLP_FLOAT time4 = 0.0;
    HPRLP_FLOAT time6 = 0.0;
    HPRLP_FLOAT time8 = 0.0;
    HPRLP_FLOAT time = 0.0;
    HPRLP_FLOAT folding_time = 0.0;
    HPRLP_FLOAT presolve_time = 0.0;
    int iter4 = 0;
    int iter6 = 0;
    int iter8 = 0;
    int iter = 0;

    char status[64];  // Status string: "OPTIMAL", "TIME_LIMIT", "ITER_LIMIT", "ERROR", etc.

    // Solution vectors (allocated on host)
    HPRLP_FLOAT *x = nullptr;     // Primal solution
    HPRLP_FLOAT *y = nullptr;     // Dual solution
    HPRLP_FLOAT *z = nullptr;     // Bound dual solution

    HPRLP_time timing;

    HPRLP_FLOAT interior_percentage = 100.0;
    int sieved_activation_checks = 0;
    int sieved_active_iterations = 0;
    int sieved_first_iteration = -1;
    int sieved_rebuilds = 0;
    HPRLP_FLOAT sieved_build_time = 0.0;
    int sieved_last_trigger_iteration = -1;
    HPRLP_FLOAT sieved_last_free_ratio = 1.0;
    HPRLP_FLOAT sieved_last_trigger_residual =
        std::numeric_limits<HPRLP_FLOAT>::infinity();
    HPRLP_FLOAT sieved_last_trigger_sigma =
        std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    int sieved_last_free_columns = 0;
    HPRLP_FLOAT sieved_active_iteration_ratio = 0.0;
    HPRLP_FLOAT sieved_average_column_ratio = 1.0;
    HPRLP_FLOAT sieved_average_nnz_ratio = 1.0;
    HPRLP_FLOAT sieved_minimum_column_ratio = 1.0;
    HPRLP_FLOAT sieved_minimum_nnz_ratio = 1.0;

    HPRLP_FLOAT sieved_lambda = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    bool sieved_lambda_valid = false;
    int sieved_lambda_estimates = 0;
    long long sieved_lambda_iterations = 0;
    HPRLP_FLOAT sieved_lambda_time = 0.0;
    HPRLP_FLOAT iteration_lambda = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    bool sieved_lambda_engaged = false;
    int sieved_lambda_activations = 0;
    int sieved_lambda_retries = 0;

};

struct HPRLP_batched_results {
    int m = 0;
    int n = 0;
    int batch_size = 0;

    // Column-major host arrays: x/z are n x batch_size, y is m x batch_size.
    HPRLP_FLOAT *x = nullptr;
    HPRLP_FLOAT *y = nullptr;
    HPRLP_FLOAT *z = nullptr;

    HPRLP_FLOAT *primal_obj = nullptr;
    HPRLP_FLOAT *residuals = nullptr;
    HPRLP_FLOAT *gap = nullptr;
    int *iter = nullptr;

    // batch_size contiguous status strings, each 64 bytes.
    char *status = nullptr;

    HPRLP_FLOAT time = 0.0;
    HPRLP_FLOAT setup_time = 0.0;
    HPRLP_FLOAT solve_time = 0.0;
    HPRLP_FLOAT power_time = 0.0;
};
struct LP_info_cpu {
    int m, n;
    sparseMatrix *A;  // AT will be generated on GPU from A
    HPRLP_FLOAT *AL;
    HPRLP_FLOAT *AU;
    HPRLP_FLOAT *c;
    HPRLP_FLOAT *l;
    HPRLP_FLOAT *u;
    HPRLP_FLOAT obj_constant;
};
/**
 * High-level LP data structure with explicit array sizes.
 * This is designed for easy interfacing with Python, Julia, MATLAB.
 *
 * Arrays are owned by the caller and should NOT be freed by the solver.
 */
struct HPRLP_LP_Data {
    // Problem dimensions
    int m;              // Number of constraints
    int n;              // Number of variables
    int nnz;            // Number of non-zeros in constraint matrix

    // Constraint matrix in CSR or CSC format
    int *rowPtr;        // Size: m+1 (CSR) or n+1 (CSC)
    int *colIndex;      // Size: nnz
    HPRLP_FLOAT *values;  // Size: nnz
    bool is_csc;        // true if CSC format, false if CSR format

    // Constraint bounds: AL <= A*x <= AU
    HPRLP_FLOAT *AL;    // Size: m (lower bounds)
    HPRLP_FLOAT *AU;    // Size: m (upper bounds)

    // Variable bounds: l <= x <= u
    HPRLP_FLOAT *l;     // Size: n (lower bounds)
    HPRLP_FLOAT *u;     // Size: n (upper bounds)

    // Objective: minimize c'*x
    HPRLP_FLOAT *c;     // Size: n (objective coefficients)
};
