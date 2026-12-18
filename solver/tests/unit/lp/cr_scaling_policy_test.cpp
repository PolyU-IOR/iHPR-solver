#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../../src/lp/scaling/cr_policy.h"
#include "../../../src/lp/scaling/cr_structure.h"
#include <algorithm>
#include <cassert>
#include <iostream>

int main() {
    using namespace hprlp::cr;
    assert(!enabled(nullptr) && !enabled("0") && !enabled("true"));
    assert(enabled("1"));
    for (bool default_value : {hprlp::constants::DEFAULT_CR_DEGREE_GROUP_ROWS,
                               hprlp::constants::DEFAULT_CR_EXTREME_ROWS}) {
        assert(default_value && enabled(nullptr, default_value));
        assert(enabled("1", default_value));
        assert(!enabled("0", default_value) && !enabled("", default_value));
        assert(!enabled("true", default_value) && !enabled("invalid", default_value));
    }
    // Diagnostic switches still use the default-off form above.
    assert(!enabled(nullptr, false));
    assert(degree_bucket(0) == 0 && degree_bucket(1) == 1);
    assert(degree_bucket(INT32_MAX) == 31);
    assert(fine_degree_bucket(2) == 3 && fine_degree_bucket(3) == 4);
    assert(fine_degree_bucket(INT32_MAX) == 62);
    assert(!structure_worth_grouping(999999, 0.1, 2.0));
    assert(structure_worth_grouping(1000000, 0.30, 1.05));
    assert(!structure_worth_grouping(1000000, 0.31, 2.0));
    assert(!structure_worth_grouping(1000000, 0.1, 1.04));
    assert(!structure_worth_grouping(1000000, NAN, INFINITY));
    assert(!worth_probing(0.999) && worth_probing(1.0));
    assert(faster(1.0, 0.98) && !faster(1.0, 0.981));
    assert(!faster(1.0, -1.0) && !faster(1.0, NAN));
    assert(!faster(INFINITY, 1.0));
    assert(!extreme_worth_using(0, 0));
    assert(!extreme_worth_using(2, 2 * 5120));
    assert(extreme_worth_using(2, 2 * 5120 + 1));
    assert(!extreme_worth_using(1, static_cast<std::uint64_t>(INT32_MAX) + 1));
    assert(fingerprint_bytes(nullptr, 0) == fnv_seed);
    assert(fingerprint_bytes("hello", 5) == 0xa430d84680aabd0bULL);
    const auto first = fingerprint_bytes("he", 2);
    assert(fingerprint_bytes("llo", 3, first) == fingerprint_bytes("hello", 5));
    const auto stats = compute_degree_statistics({0, 1, 2, 4});
    assert(stats.count == 4 && stats.empty == 1 && stats.total == 7);
    assert(stats.minimum == 0 && stats.maximum == 4 && stats.p50 == 1);
    assert(stats.p90 == 4 && stats.p99 == 4);
    assert(stats.warp_active_fraction == 7.0 / 128.0);
    assert(stats.grouped_warp_active_fraction == 1.0 / 32.0);
    const auto empty = compute_degree_statistics({});
    assert(empty.count == 0 && empty.warp_active_fraction == 1.0);
    const auto excluded = exclude_extreme_degrees({2048, 2049, 6000}, 2048);
    assert(excluded.extreme_count == 2 && excluded.extreme_edges == 8049);
    assert(excluded.degrees == std::vector<int>({2048, 0, 0}));
    bool negative_threw = false;
    try { compute_degree_statistics({-1}); }
    catch (const std::runtime_error &) { negative_threw = true; }
    assert(negative_threw);
    const std::vector<int> offsets{0, 0, 1, 4, 6, 7, 7, 15};
    for (bool fine : {false, true}) {
        auto ids = grouped_row_ids(offsets, 15, fine);
        assert(ids.size() % warp_size == 0);
        std::vector<int> seen(7, 0);
        int previous_bucket = -1, previous_row = -1;
        for (std::size_t slot = 0; slot < ids.size(); ++slot) {
            int row = ids[slot];
            if (row < 0) continue;
            ++seen[row];
            const int degree = offsets[row + 1] - offsets[row];
            const int bucket = fine ? fine_degree_bucket(degree) : degree_bucket(degree);
            if (bucket != previous_bucket) assert(slot % warp_size == 0);
            else assert(row > previous_row);
            assert(bucket >= previous_bucket);
            previous_bucket = bucket;
            previous_row = row;
        }
        assert(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
    }
    auto ids = grouped_row_ids(offsets, 15, false, 2);
    assert(std::count(ids.begin(), ids.end(), 2) == 0);
    assert(std::count(ids.begin(), ids.end(), 6) == 0);
    assert(grouped_row_ids({0}, 0, false).empty());
    for (const auto &bad : std::vector<std::vector<int>>{{}, {1}, {0, -1, 0}, {0, 3, 2}}) {
        bool threw = false;
        try { grouped_row_ids(bad, 2, false); }
        catch (const std::invalid_argument &) { threw = true; }
        assert(threw);
    }
    std::cout << "cr_scaling_policy_test: PASS\n";
}
