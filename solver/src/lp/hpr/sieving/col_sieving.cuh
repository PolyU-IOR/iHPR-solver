#ifndef HPRLP_COL_SIEVING_CUH
#define HPRLP_COL_SIEVING_CUH

#include "../../state/model.cuh"

// Column engine interface. Public sieved parameters and combined result fields
// remain axis-neutral; row execution has its own interface in row_sieving.cuh.

// Admission and rebuild policy

constexpr HPRLP_FLOAT HPRLP_SIEVED_ENTER_RESIDUAL = 1e-2;
constexpr HPRLP_FLOAT HPRLP_SIEVED_ENTER_RATIO = 0.5;
constexpr int HPRLP_SIEVED_ENTER_STABLE = 3;
constexpr HPRLP_FLOAT HPRLP_SIEVED_ENTER_FAST_RATIO = 0.30;
constexpr int HPRLP_SIEVED_REBUILD_INTERVAL = 1000;
constexpr HPRLP_FLOAT HPRLP_SIEVED_REBUILD_FAST_RATIO = 0.05;
constexpr int HPRLP_SIEVED_REBUILD_FAST_INTERVAL = 300;

// Read-only column-storage view for internal regression tests
//
// Valid until maintenance next rebuilds or destroys the sieved workspace.
// This view borrows existing storage rather than constructing another matrix.
struct HPRLP_sieved_column_view {
    int full_columns = 0;
    int rows = 0;
    int base_columns = 0;
    int delta_columns = 0;
    // Internal storage diagnostics; no public result/API layout change.
    bool unified_support = false;
    int unified_appends = 0;
    int unified_repacks = 0;
    int unified_column_capacity = 0;
    long long unified_nnz_at_repack = 0;
    bool uses_nonempty_cusparse_y = false;
    bool defers_empty_rows = false;
    int nonempty_rows = 0;
    const sparseMatrix *A = nullptr;
    const sparseMatrix *AT = nullptr;
    const sparseMatrix *delta_A = nullptr;
    const sparseMatrix *delta_AT = nullptr;
    const int *base_to_original = nullptr;
    const int *delta_to_original = nullptr;
    const std::uint8_t *full_x_bar_mask = nullptr;
    const HPRLP_FLOAT *x_bar = nullptr;
    const HPRLP_FLOAT *lower = nullptr;
    const HPRLP_FLOAT *upper = nullptr;
    const HPRLP_FLOAT *objective = nullptr;
    const HPRLP_FLOAT *delta_x_bar = nullptr;
    const HPRLP_FLOAT *delta_lower = nullptr;
    const HPRLP_FLOAT *delta_upper = nullptr;
    const HPRLP_FLOAT *delta_objective = nullptr;
    const HPRLP_FLOAT *row_fixed_shift = nullptr;
};

bool hprlp_get_sieved_column_view(
    const HPRLP_workspace_gpu *workspace,
    HPRLP_sieved_column_view *view);

// Solve lifetime

void hprlp_initialize_sieved_matrix_state(HPRLP_workspace_gpu *workspace);
void hprlp_free_sieved_matrix_state(HPRLP_workspace_gpu *workspace);

// Epoch boundaries and update callbacks

// Production restart ordering: flush before changing last_x, prepare the
// epoch, execute its k0 full X, then select N0 with finish_epoch_after_x.
// Old sieved storage is dormant while pending; no pre-X build or estimate.
void hprlp_prepare_sieving_epoch(HPRLP_workspace_gpu *workspace);
// The caller flushes sieved/deferred state before installing a new anchor.
// Park the column engine during a row epoch, retaining only physical caches
// and cumulative statistics. All column callbacks/views stay unavailable.
void hprlp_suspend_sieving_epoch(HPRLP_workspace_gpu *workspace);
bool hprlp_sieving_epoch_pending(const HPRLP_workspace_gpu *workspace);
void hprlp_sieving_finish_epoch_after_x(HPRLP_workspace_gpu *workspace);
// Choose the empty fixed subset until the next epoch. Flush before discarding
// physical storage; the caller selects global lambda before the next normal Y.
void hprlp_disable_sieving_for_epoch(HPRLP_workspace_gpu *workspace);
// Immediate N_-1 initialization retained for independent kernel/oracle
// fixtures. Production uses the explicit post-X entry points above.
void hprlp_begin_sieving_epoch(HPRLP_workspace_gpu *workspace);
// Fast full graphs use the global metric and only release candidates on
// device. Nonzero anchors are conservatively released; zero anchors are
// retained only when the accepted X is exactly zero. No host synchronization.
void hprlp_sieving_after_fast_x(HPRLP_workspace_gpu *workspace);
bool hprlp_sieving_full_graph_allowed(const HPRLP_workspace_gpu *workspace);
void hprlp_sieving_release_unprofitable(HPRLP_workspace_gpu *workspace);
bool hprlp_update_epoch_sieved_lambda(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    int iteration,
    bool first);
bool hprlp_sieving_has_fixed(const HPRLP_workspace_gpu *workspace);
int hprlp_sieving_free_columns(const HPRLP_workspace_gpu *workspace);
// Device mask: HPRLP_XBAR_AT_LOWER/UPPER are fixed; INTERIOR (3) is free.
const std::uint8_t *hprlp_sieving_mask(const HPRLP_workspace_gpu *workspace);
// Call after a canonical full X projection, before the same pair's Y update.
// The full vectors must already be current (flush sieved before full X).
// Returns whether this normal projection released any fixed columns.
bool hprlp_sieving_after_normal_x(HPRLP_workspace_gpu *workspace);
// Incorporate releases into the sieved operator before the same pair's
// metric/Y update. Full vectors remain authoritative; existing sieved
// iterate vectors are stale until sync_from_full after Y/Halpern. This prepares
// matrix/static delta metadata only, not a complete sieved iterate.
void hprlp_sieving_prepare_normal_operator(HPRLP_workspace_gpu *workspace);
// Convenience for callers that have already completed the full normal pair:
// prepare the operator and gather the completed state in one call.
void hprlp_sieving_finish_normal(HPRLP_workspace_gpu *workspace);
// Diagnostic helper for certified-bound GPU fixtures; not used in production.
void hprlp_record_sieving_metric(
    HPRLP_workspace_gpu *workspace,
    HPRLP_FLOAT bound,
    HPRLP_FLOAT chosen,
    bool first_selection,
    double seconds);

// Candidate observation and physical admission

bool hprlp_refresh_sieved_matrix_mask(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    bool force_refresh = false);

void hprlp_update_sieved_matrix_mode(
    HPRLP_workspace_gpu *workspace,
    LP_info_gpu *lp,
    Scaling_info *scaling,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    int iteration,
    bool residuals_refreshed,
    bool next_iteration_checks,
    bool epoch_candidate_ready = false);

void hprlp_maybe_reset_sieved_matrix_mask_on_restart(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    int iteration,
    int restart_flag);

// Full/sieved state transfers and execution

void hprlp_flush_sieved_matrix_state(HPRLP_workspace_gpu *workspace);
void hprlp_sync_sieved_matrix_state_from_full(HPRLP_workspace_gpu *workspace);
int hprlp_launch_sieved_matrix_iterations(
    HPRLP_workspace_gpu *workspace,
    int iteration,
    int restart_flag,
    int requested_iterations);
bool hprlp_sieved_matrix_active(const HPRLP_workspace_gpu *workspace);

// Spectral epoch control

// Called only after a real restart has reset the Halpern anchor.
void hprlp_restart_sieved_lambda_epoch(
    HPRLP_workspace_gpu *workspace,
    int iteration);
// False prevents further iteration when an engaged epoch cannot obtain a valid estimate.
bool hprlp_update_sieved_lambda(
    HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters,
    const HPRLP_residuals *residuals,
    int iteration);

// Profiling and combined-result collection

void hprlp_print_sieved_matrix_profile(const HPRLP_workspace_gpu *workspace);
void hprlp_collect_sieved_matrix_results(
    const HPRLP_workspace_gpu *workspace,
    HPRLP_results *results);

#endif  // HPRLP_COL_SIEVING_CUH
