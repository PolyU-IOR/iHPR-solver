#ifndef HPRLP_SIEVING_DISPATCH_CUH
#define HPRLP_SIEVING_DISPATCH_CUH

#include "entry_policy.h"
#include <cmath>
#include <limits>
#include <stdexcept>

struct HPRLP_workspace_gpu;
struct HPRLP_sieving_dispatch_state;

enum class HPRLP_sieving_direction { Columns, Rows };

// This is a direction-selection hint from a completed full normal pair, not
// either engine's mathematical epoch mask. The selected engine's first normal
// pair must still establish its own legal
// nested set. Candidate masks here may gain and lose members at every sample.
struct HPRLP_sieving_dispatch_snapshot {
    bool valid = false;
    bool residual_valid = false;
    long long iteration = -1;
    long long observations = 0;
    int columns = 0, rows = 0;
    int column_free = 0, row_retained = 0;
    int column_changes = 0, row_changes = 0;
    int column_stable_checks = 0, row_stable_checks = 0;
    double column_ratio = 1.0, row_ratio = 1.0;
    double residual = std::numeric_limits<double>::infinity();
    bool column_ready = false, row_ready = false;
};

// Pure host policy, also used by the device observer after its two reductions.
// Stability counts identical consecutive memberships after the initial sample;
// a different set with the same cardinality resets stability to zero.
inline bool hprlp_sieving_dispatch_policy_observe(
    HPRLP_sieving_dispatch_snapshot &snapshot, int columns, int rows,
    int column_free, int row_retained, int column_changes, int row_changes,
    double residual, long long iteration) {
    if (iteration < 0 ||
        (snapshot.observations && iteration <= snapshot.iteration)) return false;
    if (columns < 0 || rows < 0 || column_free < 0 || column_free > columns ||
        row_retained < 0 || row_retained > rows || column_changes < 0 ||
        column_changes > columns || row_changes < 0 || row_changes > rows)
        throw std::invalid_argument("invalid sieving direction candidate counts");
    if (snapshot.observations &&
        (columns != snapshot.columns || rows != snapshot.rows))
        throw std::invalid_argument("sieving direction dimensions changed");
    const auto next_stability = [](int previous, int changes, bool first) {
        return first || changes ? 0 :
            (previous < std::numeric_limits<int>::max() ? previous + 1 : previous);
    };
    const bool first = snapshot.observations == 0;
    snapshot.column_stable_checks = next_stability(
        snapshot.column_stable_checks, column_changes, first);
    snapshot.row_stable_checks = next_stability(
        snapshot.row_stable_checks, row_changes, first);
    snapshot.valid = true;
    snapshot.iteration = iteration;
    ++snapshot.observations;
    snapshot.columns = columns; snapshot.rows = rows;
    snapshot.column_free = column_free; snapshot.row_retained = row_retained;
    snapshot.column_changes = column_changes; snapshot.row_changes = row_changes;
    snapshot.column_ratio = columns ? static_cast<double>(column_free) / columns : 1.0;
    snapshot.row_ratio = rows ? static_cast<double>(row_retained) / rows : 1.0;
    snapshot.residual = residual;
    snapshot.residual_valid = std::isfinite(residual) && residual >= 0.0;
    snapshot.column_ready = hprlp_sieving_entry_allowed(residual, column_free, columns) &&
        2LL * column_free < columns &&
        (snapshot.column_stable_checks >= 3 || 10LL * column_free < 3LL * columns);
    snapshot.row_ready = hprlp_sieving_entry_allowed(residual, row_retained, rows) &&
        row_retained > 0 &&
        2LL * row_retained < rows &&
        (snapshot.row_stable_checks >= 3 || 10LL * row_retained < 3LL * rows);
    return true;
}

inline HPRLP_sieving_direction hprlp_sieving_dispatch_policy_choose(
    const HPRLP_sieving_dispatch_snapshot &snapshot,
    HPRLP_sieving_direction previous = HPRLP_sieving_direction::Columns) {
    if (!snapshot.valid) return previous;
    // Exact cross multiplication keeps equal ratios column-preferred.
    if (snapshot.row_ready && (!snapshot.column_ready ||
        static_cast<long long>(snapshot.row_retained) * snapshot.columns <
        static_cast<long long>(snapshot.column_free) * snapshot.rows))
        return HPRLP_sieving_direction::Rows;
    if (snapshot.column_ready) return HPRLP_sieving_direction::Columns;
    return previous;
}

// Per-solve latch, not per-epoch state. Candidate preparation alone does not
// choose the solve's axis: latch on a launched sieved update or on a column
// normal pair that actually uses the sieved metric. Full fallback and restarts
// never clear it. Keeping it separate from snapshot invalidation is essential.
struct HPRLP_sieving_direction_lock {
    bool locked = false;
    HPRLP_sieving_direction direction = HPRLP_sieving_direction::Columns;

    HPRLP_sieving_direction choose(
        const HPRLP_sieving_dispatch_snapshot &snapshot,
        HPRLP_sieving_direction previous) const {
        return locked ? direction : hprlp_sieving_dispatch_policy_choose(snapshot, previous);
    }

    bool record_use(HPRLP_sieving_direction used) {
        if (locked) {
            if (used != direction)
                throw std::logic_error("sieving direction changed after first use");
            return false;
        }
        direction = used;
        locked = true;
        return true;
    }
};

inline void hprlp_sieving_dispatch_policy_invalidate(
    HPRLP_sieving_dispatch_snapshot &snapshot) {
    snapshot.valid = false;
    snapshot.column_ready = snapshot.row_ready = false;
}

HPRLP_sieving_dispatch_state *hprlp_create_sieving_dispatch(
    const HPRLP_workspace_gpu *workspace);
void hprlp_destroy_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
                                  const HPRLP_workspace_gpu *workspace);

// Queue candidates from a completed normal pair before the residual fetch on
// the same stream. The pinned D2H transfer shares that fetch's synchronization.
// Only one observation may be pending. Duplicate/out-of-order IDs do no GPU
// work; a different ID cannot overwrite a pending observation. Queueing updates
// private membership history, so a pending sample may be discarded only when
// the solver exits, never while continuing to another sample.
bool hprlp_queue_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
    const HPRLP_workspace_gpu *workspace, long long iteration);

// Caller must have completed workspace->stream through the queued D2H copy,
// normally by compute_residuals. Consume the matching normal residual exactly
// once, at the original host decision site. No GPU work or synchronization.
bool hprlp_finalize_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
    const HPRLP_workspace_gpu *workspace, double residual, long long iteration);

// Synchronous convenience wrapper, including for independent GPU fixtures.
// Caller certifies fresh normal X/Y bars and their matching residual. It is
// never called on initial diagnostics or fast/sieved output. None of these
// observation functions changes solver vectors, mathematical masks or metrics.
bool hprlp_observe_sieving_dispatch(HPRLP_sieving_dispatch_state *state,
    const HPRLP_workspace_gpu *workspace, double residual, long long iteration);
HPRLP_sieving_dispatch_snapshot hprlp_get_sieving_dispatch_snapshot(
    const HPRLP_sieving_dispatch_state *state);

// Call only at a real restart boundary. No usable candidate retains previous;
// the initial default is Columns. Engine admission may still select full work.
HPRLP_sieving_direction hprlp_choose_sieving_direction(
    const HPRLP_sieving_dispatch_state *state,
    HPRLP_sieving_direction previous = HPRLP_sieving_direction::Columns);

// Use when the caller cannot associate the previous sample with a requested
// decision. This discards decision freshness, not membership history. No new
// epoch or mathematical-set initialization is performed by this module.
void hprlp_invalidate_sieving_dispatch(HPRLP_sieving_dispatch_state *state);
const char *hprlp_sieving_direction_name(HPRLP_sieving_direction direction);

#endif
