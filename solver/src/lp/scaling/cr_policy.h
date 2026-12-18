#ifndef HPRLP_CR_POLICY_H
#define HPRLP_CR_POLICY_H

#include "../../common/lp_constants.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#ifdef __CUDACC__
#define HPRLP_CR_HD __host__ __device__
#else
#define HPRLP_CR_HD
#endif

namespace hprlp { namespace cr {
constexpr int warp_size = 32;
constexpr int bucket_count = 32;
constexpr int fine_bucket_count = 64;
constexpr int min_group_nnz = 1000000;
constexpr double max_original_active = 0.30;
constexpr double min_predicted_speedup = 1.05;
constexpr double runtime_ratio = 0.98;
constexpr double min_probe_ms = 1.0;
constexpr int extreme_row_threshold = 2048;
constexpr int extreme_min_average_degree = 5120;
constexpr int extreme_tile_size = 1024;
constexpr int extreme_ordered_sum_unroll = 8;

inline bool extreme_worth_using(std::uint64_t rows, std::uint64_t edges) {
    return rows > 0 && rows <= static_cast<std::uint64_t>(INT32_MAX) &&
        edges <= static_cast<std::uint64_t>(INT32_MAX) &&
        edges > rows * extreme_min_average_degree;
}

inline bool enabled(const char *value, bool default_value = false) {
    return value == nullptr ? default_value : std::strcmp(value, "1") == 0;
}

constexpr std::uint64_t fnv_seed = 14695981039346656037ULL;
inline std::uint64_t fingerprint_bytes(
        const void *data, std::size_t count, std::uint64_t hash = fnv_seed) {
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < count; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

HPRLP_CR_HD inline int degree_bucket(int degree) {
    int bucket = 0;
    while (degree > 0) { ++bucket; degree >>= 1; }
    return bucket;
}

HPRLP_CR_HD inline int fine_degree_bucket(int degree) {
    if (degree == 0) return 0;
    const int bits = degree_bucket(degree);
    const int lower = 1 << (bits - 1);
    return 2 * bits - 1 + (2 * (degree - lower) >= lower ? 1 : 0);
}

inline bool structure_worth_grouping(std::uint64_t nnz,
                                     double active, double speedup) {
    return nnz >= min_group_nnz && std::isfinite(active) &&
        std::isfinite(speedup) && active <= max_original_active &&
        speedup >= min_predicted_speedup;
}

inline bool worth_probing(double baseline_ms) {
    return std::isfinite(baseline_ms) && baseline_ms >= min_probe_ms;
}

inline bool faster(double baseline_ms, double candidate_ms) {
    return worth_probing(baseline_ms) && std::isfinite(candidate_ms) &&
        candidate_ms >= 0.0 && candidate_ms <= baseline_ms * runtime_ratio;
}

// Preserve row order within each bucket; -1 pads every bucket to a warp.
inline std::vector<int> grouped_row_ids(
        const std::vector<int> &row_ptr, int nnz, bool fine,
        int max_degree = std::numeric_limits<int>::max()) {
    if (row_ptr.empty() || row_ptr.front() != 0 || nnz < 0 ||
        row_ptr.back() != nnz || max_degree < 0 ||
        row_ptr.size() - 1 > static_cast<std::size_t>(INT32_MAX)) {
        throw std::invalid_argument("invalid CR CSR offsets");
    }
    std::vector<std::vector<int>> buckets(fine ? fine_bucket_count : bucket_count);
    for (std::size_t row = 0; row + 1 < row_ptr.size(); ++row) {
        const int start = row_ptr[row], end = row_ptr[row + 1];
        if (start < 0 || end < start || end > nnz) {
            throw std::invalid_argument("invalid CR CSR offset ordering");
        }
        const int degree = end - start;
        if (degree > max_degree) continue;
        const int bucket = fine ? fine_degree_bucket(degree) : degree_bucket(degree);
        buckets[bucket].push_back(static_cast<int>(row));
    }
    std::vector<int> ids;
    for (const auto &bucket : buckets) {
        ids.insert(ids.end(), bucket.begin(), bucket.end());
        if (!bucket.empty()) {
            while (ids.size() % warp_size != 0) ids.push_back(-1);
        }
        if (ids.size() > static_cast<std::size_t>(INT32_MAX)) {
            throw std::overflow_error("CR grouped row count exceeds int range");
        }
    }
    return ids;
}
}} // namespace hprlp::cr
#undef HPRLP_CR_HD
#endif
