#ifndef HPRLP_ROW_SIEVING_CUH
#define HPRLP_ROW_SIEVING_CUH

#include "../../state/model.cuh"

struct HPRLP_row_sieving_state;

// Read-only row-storage view

// Internal read-only diagnostics, valid until the next normal selection/reset.
// Mask 1 means retained; zero-anchor eligibility follows updated Algorithm 11.1.
struct HPRLP_row_sieving_view {
    bool active = false;
    bool metric_valid = false;
    bool metric_engaged = false;
    HPRLP_FLOAT iteration_lambda = 0.0;
    HPRLP_FLOAT sieved_lambda = std::numeric_limits<HPRLP_FLOAT>::quiet_NaN();
    long long lambda_estimates = 0, lambda_iterations = 0;
    long long lambda_activations = 0, lambda_retries = 0;
    double lambda_seconds = 0.0;
    int retained_rows = 0;
    long long retained_nnz = 0;
    long long normal_updates = 0;
    long long sieved_updates = 0;
    long long rebuilds = 0;
    // Full builds include repacks; appends exclude repacks. Every support
    // change still regenerates the transpose/plans and invalidates graphs.
    long long appends = 0;
    long long repacks = 0;
    long long transposes = 0;
    long long plan_rebuilds = 0;
    long long capacity_grows = 0;
    long long graph_captures = 0;
    long long reuses = 0;
    long long state_gathers = 0;
    double build_seconds = 0.0;
    double full_build_seconds = 0.0;
    double append_seconds = 0.0;
    double repack_seconds = 0.0;
    // Substage values below measure host submission/allocation, overlap total
    // support wall time, and introduce no additional timing synchronization.
    double transpose_seconds = 0.0;
    double plan_seconds = 0.0;
    double capacity_seconds = 0.0;
    double graph_capture_seconds = 0.0;
    double maintenance_seconds = 0.0;
    const std::uint8_t *retained_mask = nullptr;
    const int *retained_indices = nullptr;
    int physical_rows = 0;
    long long physical_nnz = 0;
    long long nnz_capacity = 0;
    long long nnz_at_repack = 0;
    bool unified_support = false;
    int physical_offset_bits = 0;
};

// Solve lifetime and epoch reset

// The workspace owns full x/y, anchors and projected outputs. This object owns
// only selected-row storage; it never changes last_x/last_y or bars.
HPRLP_row_sieving_state *hprlp_create_row_sieving(HPRLP_workspace_gpu *workspace);
void hprlp_destroy_row_sieving(
    HPRLP_row_sieving_state *state,
    HPRLP_workspace_gpu *workspace);
void hprlp_reset_row_sieving(
    HPRLP_row_sieving_state *state,
    HPRLP_workspace_gpu *workspace);

// Membership and admission

// Call immediately after a canonical full check X/Y pair at local epoch_k.
// D is nested within an epoch: D_new=D_old intersect {y_bar==0}. Reset
// permits a fresh D only at the new epoch's k0=0 normal pair. Admission may
// conservatively restore all rows (D empty) for the rest of the epoch.
// Initial eligibility is last_y==0, then each normal intersects with y_bar==0.
// At k0 a legal conservative subset can retain the cached support unless the
// newly eligible deletions save >=40% NNZ (positive), or only their full set
// meets sieved admission. Storage append/repack never changes this set rule.
// require_small_support rechecks the actual legal retained set (<5%) when
// the normal residual has not crossed 1e-2. It does not relax metric gates.
// The pair may already have advanced the device Halpern counter. No other
// producer may overwrite y_bar/last_y before this call.
void hprlp_row_sieving_after_normal(
    HPRLP_row_sieving_state *state,
    HPRLP_workspace_gpu *workspace,
    int epoch_k,
    bool allow_sieved = true, bool require_small_support = false);
// Algorithm 11.2: after full X and compute_y_check_product_gpu have produced
// ws->Ax=A*x_hat, select the nested rows and the SAME normal pair's metric.
// This call never changes x/y, bars, anchors or Halpern counters. It may build
// the operator and estimate its spectrum. Upload the chosen metric, finish Y
// from that same Ax, advance Halpern once, then call finish_normal to gather y.
// At k0 choose lambda_-1=lambda_0 lazily from B_0, which contains B_-1.
void hprlp_row_sieving_before_normal_y(
    HPRLP_row_sieving_state *state, HPRLP_workspace_gpu *workspace,
    const HPRLP_parameters *parameters, const HPRLP_residuals *residuals,
    int epoch_k, bool allow_sieved = true, bool require_small_support = false);
void hprlp_row_sieving_finish_normal(
    HPRLP_row_sieving_state *state, HPRLP_workspace_gpu *workspace);

// A profitability exit restores every row and stays disabled until restart.
// It never creates a new selection epoch or changes the current iterate.
void hprlp_disable_row_sieving_for_epoch(
    HPRLP_row_sieving_state *state,
    HPRLP_workspace_gpu *workspace);
bool hprlp_row_sieving_active(const HPRLP_row_sieving_state *state);

// Sieved execution

// Advances device Halpern factors once per pair and returns the actual count.
// Full x/y remain authoritative; bars and normal residual scratch stay intact.
int hprlp_launch_row_sieving(
    HPRLP_row_sieving_state *state,
    HPRLP_workspace_gpu *workspace,
    int requested_iterations);

// Diagnostics and combined-result collection

HPRLP_row_sieving_view hprlp_get_row_sieving_view(const HPRLP_row_sieving_state *state);
void hprlp_collect_row_sieving(
    const HPRLP_row_sieving_state *state,
    const HPRLP_workspace_gpu *workspace,
    HPRLP_results *results);
// Merge row work and spectral counters into already collected column totals.
// When the current epoch belongs to this row engine, also replace metric fields.
void hprlp_accumulate_row_sieving_results(
    const HPRLP_row_sieving_state *state,
    const HPRLP_workspace_gpu *workspace,
    HPRLP_results *results);
void hprlp_print_row_sieving(const HPRLP_row_sieving_state *state);

#endif  // HPRLP_ROW_SIEVING_CUH
