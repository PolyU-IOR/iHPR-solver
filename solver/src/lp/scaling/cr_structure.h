#ifndef HPRLP_CR_STRUCTURE_H
#define HPRLP_CR_STRUCTURE_H
#include "cr_policy.h"
#include <algorithm>
#include <numeric>
namespace hprlp { namespace cr {
struct DegreeStatistics {
    int count;
    int empty;
    int minimum;
    int p50;
    int p90;
    int p99;
    int maximum;
    long long total;
    double mean;
    double coefficient_of_variation;
    double max_over_mean;
    double top1_nnz_fraction;
    double warp_active_fraction;
    double grouped_warp_active_fraction;
};

struct ExtremeExcludedDegrees {
    std::vector<int> degrees;
    int extreme_count;
    long long extreme_edges;
};

struct ExtremeDegreeCounts {
    int count;
    long long edges;
};

inline ExtremeDegreeCounts count_extreme_degrees(
    const std::vector<int>& degrees,
    int threshold) {
    ExtremeDegreeCounts result{0, 0LL};
    for (int degree : degrees) {
        if (degree > threshold) {
            ++result.count;
            result.edges += degree;
        }
    }
    return result;
}

inline ExtremeExcludedDegrees exclude_extreme_degrees(
    const std::vector<int>& degrees,
    int threshold) {
    ExtremeExcludedDegrees result{degrees, 0, 0LL};
    for (std::size_t index = 0; index < result.degrees.size(); ++index) {
        const int degree = result.degrees[index];
        if (degree > threshold) {
            ++result.extreme_count;
            result.extreme_edges += degree;
            result.degrees[index] = 0;
        }
    }
    return result;
}

inline int nearest_rank(const std::vector<int>& sorted_degrees, double probability) {
    const std::size_t count = sorted_degrees.size();
    const std::size_t rank = static_cast<std::size_t>(
        std::ceil(probability * static_cast<double>(count)));
    const std::size_t index = rank == 0 ? 0 : rank - 1;
    return sorted_degrees[index];
}

inline DegreeStatistics compute_degree_statistics(const std::vector<int>& degrees) {
    if (degrees.empty()) {
        DegreeStatistics empty{};
        empty.warp_active_fraction = 1.0;
        empty.grouped_warp_active_fraction = 1.0;
        return empty;
    }
    if (std::find_if(degrees.begin(), degrees.end(), [](int degree) {
            return degree < 0;
        }) != degrees.end()) {
        throw std::runtime_error("degree vector contains a negative value");
    }

    std::vector<int> sorted_degrees(degrees);
    std::sort(sorted_degrees.begin(), sorted_degrees.end());

    DegreeStatistics stats{};
    stats.count = static_cast<int>(degrees.size());
    stats.empty = static_cast<int>(std::count(sorted_degrees.begin(), sorted_degrees.end(), 0));
    stats.minimum = sorted_degrees.front();
    stats.p50 = nearest_rank(sorted_degrees, 0.50);
    stats.p90 = nearest_rank(sorted_degrees, 0.90);
    stats.p99 = nearest_rank(sorted_degrees, 0.99);
    stats.maximum = sorted_degrees.back();
    stats.total = std::accumulate(sorted_degrees.begin(), sorted_degrees.end(), 0LL);
    stats.mean = static_cast<double>(stats.total) / static_cast<double>(stats.count);

    long double squared_deviation_sum = 0.0L;
    for (int degree : sorted_degrees) {
        const long double deviation =
            static_cast<long double>(degree) - static_cast<long double>(stats.mean);
        squared_deviation_sum += deviation * deviation;
    }
    const long double variance = squared_deviation_sum / static_cast<long double>(stats.count);
    stats.coefficient_of_variation = stats.mean == 0.0
        ? 0.0
        : static_cast<double>(std::sqrt(variance) / static_cast<long double>(stats.mean));
    stats.max_over_mean = stats.mean == 0.0
        ? 0.0
        : static_cast<double>(stats.maximum) / stats.mean;

    const std::size_t top_count = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::ceil(0.01 * static_cast<double>(stats.count))));
    const long long top_total = std::accumulate(
        sorted_degrees.end() - top_count, sorted_degrees.end(), 0LL);
    stats.top1_nnz_fraction = stats.total == 0
        ? 0.0
        : static_cast<double>(top_total) / static_cast<double>(stats.total);

    long long charged_work = 0;
    const std::size_t warp_size = 32;
    for (std::size_t start = 0; start < degrees.size(); start += warp_size) {
        const std::size_t end = std::min(start + warp_size, degrees.size());
        const int group_max = *std::max_element(degrees.begin() + start, degrees.begin() + end);
        charged_work += static_cast<long long>(warp_size) * static_cast<long long>(group_max);
    }
    stats.warp_active_fraction = charged_work == 0
        ? 1.0
        : static_cast<double>(stats.total) / static_cast<double>(charged_work);

    const std::size_t degree_bucket_count = 32;
    std::vector<std::vector<int> > grouped_degrees(degree_bucket_count);
    for (int degree : degrees) {
        grouped_degrees[static_cast<std::size_t>(degree_bucket(degree))]
            .push_back(degree);
    }
    long long grouped_charged_work = 0;
    for (const std::vector<int>& bucket : grouped_degrees) {
        for (std::size_t start = 0; start < bucket.size(); start += warp_size) {
            const std::size_t end = std::min(start + warp_size, bucket.size());
            const int group_max = *std::max_element(
                bucket.begin() + start, bucket.begin() + end);
            grouped_charged_work +=
                static_cast<long long>(warp_size) *
                static_cast<long long>(group_max);
        }
    }
    stats.grouped_warp_active_fraction = grouped_charged_work == 0
        ? 1.0
        : static_cast<double>(stats.total) /
            static_cast<double>(grouped_charged_work);
    return stats;
}

}}
#endif
