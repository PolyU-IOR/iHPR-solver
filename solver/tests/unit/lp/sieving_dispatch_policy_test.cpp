#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../../src/lp/hpr/sieving/sieving_dispatch.cuh"

#include <cassert>
#include <climits>
#include <iostream>
#include <limits>

using Direction = HPRLP_sieving_direction;
using Snapshot = HPRLP_sieving_dispatch_snapshot;

static void sample(Snapshot &s, int free, int retained, int col_changes = 0,
                   int row_changes = 0, double residual = 1e-3,
                   int n = 100, int m = 100) {
    assert(hprlp_sieving_dispatch_policy_observe(s, n, m, free, retained,
        col_changes, row_changes, residual, s.iteration + 1));
}

int main() {
    Snapshot s;
    assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Columns);
    assert(hprlp_sieving_dispatch_policy_choose(s, Direction::Rows) == Direction::Rows);

    // Slow admission requires three unchanged checks after the first sample.
    sample(s, 40, 30, 100, 100);
    assert(!s.column_ready && !s.row_ready);
    for (int stable = 1; stable <= 3; ++stable) {
        sample(s, 40, 30);
        assert(s.column_stable_checks == stable && s.row_stable_checks == stable);
        assert(s.column_ready == (stable == 3));
        assert(s.row_ready == (stable == 3));
    }
    assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Rows);
    // Swapping membership with an equal count must reset only that direction.
    sample(s, 40, 30, 2, 0);
    assert(s.column_stable_checks == 0 && !s.column_ready);
    assert(s.row_stable_checks == 4 && s.row_ready);
    sample(s, 40, 30, 0, 2);
    assert(s.column_stable_checks == 1 && !s.row_ready);
    assert(hprlp_sieving_dispatch_policy_choose(s, Direction::Rows) == Direction::Rows);

    // Duplicate or backward snapshots never become additional stability checks.
    const auto saved = s;
    assert(!hprlp_sieving_dispatch_policy_observe(s, 100, 100, 1, 1, 0, 0,
                                                0.0, s.iteration));
    assert(!hprlp_sieving_dispatch_policy_observe(s, 100, 100, 1, 1, 0, 0,
                                                0.0, s.iteration - 1));
    assert(s.observations == saved.observations && s.column_free == saved.column_free);

    s = Snapshot{};
    sample(s, 29, 28, 100, 100);
    assert(s.column_ready && s.row_ready); // strict fast gate below thirty percent
    assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Rows);
    sample(s, 20, 20, 4, 0);
    assert(hprlp_sieving_dispatch_policy_choose(s, Direction::Rows) == Direction::Columns);
    sample(s, 19, 20, 1, 0);
    assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Columns);
    sample(s, 30, 30, 11, 10);
    assert(!s.column_ready && !s.row_ready); // equality is not the fast gate
    for (int i = 0; i < 3; ++i) sample(s, 30, 30);
    assert(s.column_ready && s.row_ready);
    assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Columns);

    // Strict physical ratios, zero rows, empty dimensions, and common gate.
    sample(s, 50, 50, 25, 25);
    for (int i = 0; i < 3; ++i) sample(s, 50, 50);
    assert(!s.column_ready && !s.row_ready);
    for (int retained : {40, 49}) {
        sample(s, 50, retained, 0, 1);
        assert(!s.row_ready); // unchanged stability gate
        for (int i = 0; i < 3; ++i) sample(s, 50, retained);
        assert(!s.column_ready && s.row_ready);
        assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Rows);
    }
    sample(s, 0, 0, 50, 49);
    assert(s.column_ready && !s.row_ready);
    sample(s, 10, 10, 10, 10, 1e-2);
    assert(!s.column_ready && !s.row_ready);
    for (double invalid : {-1.0, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()}) {
        sample(s, 10, 10, 0, 0, invalid);
        assert(!s.residual_valid && !s.column_ready && !s.row_ready);
    }
    sample(s, 10, 10);
    assert(s.column_ready && s.row_ready);
    const auto count = s.observations;
    hprlp_sieving_dispatch_policy_invalidate(s);
    assert(!s.valid && !s.column_ready && !s.row_ready);
    assert(s.observations == count);
    assert(hprlp_sieving_dispatch_policy_choose(s, Direction::Rows) == Direction::Rows);
    sample(s, 10, 10);
    assert(s.valid && s.column_ready && s.row_ready);
    s = Snapshot{};
    sample(s, 0, 0, 0, 0, 0.0, 0, 0);
    assert(s.column_ratio == 1.0 && s.row_ratio == 1.0);
    assert(!s.column_ready && !s.row_ready);

    // Early admission is axis-specific and strictly below 5%, even on a
    // changing first observation. Invalid residuals cannot bypass validity.
    Snapshot early;
    sample(early, 4, 5, 100, 100, 10.0);
    assert(early.column_ready && !early.row_ready);
    sample(early, 5, 4, 2, 2, 10.0);
    assert(!early.column_ready && early.row_ready);
    sample(early, 4, 3, 1, 1, 1e-2);
    assert(early.column_ready && early.row_ready);
    assert(hprlp_sieving_dispatch_policy_choose(early) == Direction::Rows);
    sample(early, 5, 5, 1, 2, 1e-2);
    assert(!early.column_ready && !early.row_ready);
    for (double bad : {-1.0, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        sample(early, 1, 1, 0, 0, bad);
        assert(!early.column_ready && !early.row_ready);
    }
    assert(hprlp_sieving_small_support(INT_MAX / 20, INT_MAX));
    assert(!hprlp_sieving_small_support(INT_MAX / 20 + 1, INT_MAX));
    assert(!hprlp_sieving_small_support(0, 0));
    assert(!hprlp_sieving_small_support(-1, 100));
    assert(!hprlp_sieving_small_support(101, 100));

    // Different dimensions compare fractions, not raw counts, without 32-bit overflow.
    s = Snapshot{};
    sample(s, 400000000, 100000000, 0, 0, 0.0, INT_MAX, 1000000000);
    assert(s.column_ready && s.row_ready);
    assert(hprlp_sieving_dispatch_policy_choose(s) == Direction::Rows);
    s.column_stable_checks = INT_MAX; s.row_stable_checks = INT_MAX;
    sample(s, 400000000, 100000000, 0, 0, 0.0, INT_MAX, 1000000000);
    assert(s.column_stable_checks == INT_MAX && s.row_stable_checks == INT_MAX);

    // Exact 30% comparisons use 64-bit products, including dimensions near INT_MAX.
    Snapshot boundary;
    const int below = static_cast<int>((3LL * INT_MAX) / 10);
    sample(boundary, below, below, 0, 0, 0.0, INT_MAX, INT_MAX);
    assert(boundary.column_ready && boundary.row_ready);
    sample(boundary, below + 1, below + 1, 1, 1, 0.0, INT_MAX, INT_MAX);
    assert(!boundary.column_ready && !boundary.row_ready);
    Snapshot quarter;
    sample(quarter, 25, 25, 100, 100);
    assert(quarter.column_ready && quarter.row_ready);

    // Before any engine is used, unsuccessful candidate preparation must not
    // pin the initial Columns hint. The first actual use pins either axis for
    // the entire solve, including invalid samples/full fallback and restarts.
    Snapshot row_candidate, column_candidate;
    sample(row_candidate, 80, 20, 100, 100);
    sample(column_candidate, 20, 80, 100, 100);
    for (Direction first : {Direction::Rows, Direction::Columns}) {
        HPRLP_sieving_direction_lock lock;
        assert(lock.choose(row_candidate, Direction::Columns) == Direction::Rows);
        assert(lock.choose(column_candidate, Direction::Rows) == Direction::Columns);
        assert(!lock.locked);
        assert(lock.record_use(first));
        assert(!lock.record_use(first));
        assert(lock.choose(row_candidate, Direction::Columns) == first);
        assert(lock.choose(column_candidate, Direction::Rows) == first);
        assert(lock.choose(Snapshot{}, first) == first);
        bool rejected = false;
        try { lock.record_use(first == Direction::Rows ? Direction::Columns : Direction::Rows); }
        catch (const std::logic_error &) { rejected = true; }
        assert(rejected && lock.direction == first);
    }
    HPRLP_sieving_direction_lock next_solve;
    assert(!next_solve.locked); // one instance cannot influence the next one

    bool invalid_counts = false;
    try { sample(s, -1, 10, 0, 0, 0.0, INT_MAX, 1000000000); }
    catch (const std::invalid_argument &) { invalid_counts = true; }
    assert(invalid_counts);
    bool changed_dimensions = false;
    try { sample(s, 10, 10); }
    catch (const std::invalid_argument &) { changed_dimensions = true; }
    assert(changed_dimensions);
    std::cout << "sieving_dispatch_policy_test: PASS\n";
}
