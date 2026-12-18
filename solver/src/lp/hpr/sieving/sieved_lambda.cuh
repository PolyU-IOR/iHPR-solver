#ifndef HPRLP_SIEVED_LAMBDA_CUH
#define HPRLP_SIEVED_LAMBDA_CUH

#include "../../state/model.cuh"
#include <algorithm>
#include <cmath>

constexpr HPRLP_FLOAT HPRLP_SIEVED_LAMBDA_ACTIVATION_TOL = 1e-3;

inline HPRLP_FLOAT hprlp_blend_sieved_lambda(
    HPRLP_FLOAT sieved, HPRLP_FLOAT global, HPRLP_FLOAT rho) {
    if (!std::isfinite(sieved) || sieved < 0.0 ||
        !std::isfinite(global) || global <= 0.0 || sieved > global ||
        !std::isfinite(rho) || rho < 0.0 || rho >= 1.0) {
        return std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    }
    // Note convention: rho weights the sieved spectrum; rho=0 is all-global.
    if (rho == 0.0 || sieved == global) return global;
    return sieved + (1.0 - rho) * (global - sieved);
}

inline HPRLP_FLOAT hprlp_blend_sieved_lambda_estimate(
    HPRLP_FLOAT raw_sieved, HPRLP_FLOAT global, HPRLP_FLOAT rho) {
    if (!std::isfinite(raw_sieved) || raw_sieved < 0.0 ||
        !std::isfinite(global) || global <= 0.0 || raw_sieved > global) {
        return std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    }
    // Match the reference estimator's numerical margin before rho mixing.
    // Entry/rejection gates still use raw_sieved, and global already has its
    // own margin. Neither global nor the final blend is inflated again.
    const HPRLP_FLOAT sieved = std::min(global, raw_sieved * 1.01);
    return hprlp_blend_sieved_lambda(sieved, global, rho);
}

inline bool hprlp_sieved_lambda_meets_min_drop(
    HPRLP_FLOAT sieved, HPRLP_FLOAT global, HPRLP_FLOAT minimum_drop) {
    return std::isfinite(sieved) && sieved >= 0.0 &&
        std::isfinite(global) && global > 0.0 &&
        std::isfinite(minimum_drop) && minimum_drop >= 0.0 && minimum_drop <= 1.0 &&
        sieved <= (1.0 - minimum_drop) * global;
}

// A retained lower bound can reject a new cutoff, but cannot authorize entry.
inline bool hprlp_sieved_lambda_rejection_still_applies(
    HPRLP_FLOAT lower_bound, HPRLP_FLOAT global, HPRLP_FLOAT minimum_drop) {
    return std::isfinite(lower_bound) && lower_bound >= 0.0 &&
        std::isfinite(global) && global > 0.0 &&
        std::isfinite(minimum_drop) && minimum_drop >= 0.0 && minimum_drop <= 1.0 &&
        lower_bound > (1.0 - minimum_drop) * global;
}

inline bool hprlp_sieved_lambda_eligible(
    bool sieved_active, HPRLP_FLOAT primal_residual,
    HPRLP_FLOAT dual_residual, HPRLP_FLOAT relative_gap,
    HPRLP_FLOAT activation_tolerance = HPRLP_SIEVED_LAMBDA_ACTIVATION_TOL) {
    return sieved_active && std::isfinite(activation_tolerance) && activation_tolerance > 0.0 &&
        std::isfinite(primal_residual) && std::isfinite(dual_residual) &&
        std::isfinite(relative_gap) &&
        primal_residual < activation_tolerance &&
        dual_residual < activation_tolerance &&
        std::abs(relative_gap) < activation_tolerance;
}

struct HPRLP_sieved_lambda_workspace;

enum class HPRLP_sieved_lambda_status { Converged, IterationLimit, Invalid, Rejected };

struct HPRLP_sieved_lambda_estimate {
    HPRLP_sieved_lambda_status status = HPRLP_sieved_lambda_status::Invalid;
    // Largest eigenvalue of M^T M, not its square root.
    HPRLP_FLOAT value = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    // Early rejection publishes only a lower bound, never a usable spectrum.
    HPRLP_FLOAT rejection_lower_bound = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    int iterations = 0;
};

// Borrow same-stream host-pointer-mode handles in production to avoid late
// library-handle allocations under pressure. Null handles retain owned fixtures.
HPRLP_sieved_lambda_workspace *hprlp_create_sieved_lambda_workspace(
    cudaStream_t stream,cublasHandle_t borrowed_blas=nullptr,
    cusparseHandle_t borrowed_sparse=nullptr, bool print_debug_info=false);
void hprlp_free_sieved_lambda_workspace(HPRLP_sieved_lambda_workspace *workspace);

// M stacks the existing base and delta CSR blocks, with a common column space.
// Column sieving supplies sieved AT; row sieving supplies sieved A.
// Matrix storage is borrowed only during this call. Solver vectors are untouched.
HPRLP_sieved_lambda_estimate hprlp_estimate_sieved_lambda(
    HPRLP_sieved_lambda_workspace *workspace, const sparseMatrix &base,
    const sparseMatrix *delta = nullptr, int max_iterations = 5000,
    HPRLP_FLOAT tolerance = 1e-4,
    HPRLP_FLOAT rejection_cutoff = std::numeric_limits<HPRLP_FLOAT>::infinity());

#endif
