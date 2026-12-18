#include "../../lp/state/solver.hpp"
#include "../../../include/ihpr/bqp.h"
#include <chrono>
#include <climits>
#include <cstdio>
#include <exception>
#include <type_traits>
#include <vector>

static_assert(std::is_same<HPRLP_FLOAT, double>::value,
              "BQP adapter requires HPR-LP built with binary64 values");

namespace {
struct BqpOwner {
    bqp_model model{};
    ~BqpOwner() { bqp_free(&model); }
};
struct ReadTimer {
    HPRLP_FLOAT *output;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~ReadTimer() {
        if (output) *output = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - start).count();
    }
};
void fail(char *error, size_t n, const char *message) {
    if (error && n) std::snprintf(error, n, "%s", message);
}
bool supported(const bqp_info &h, char *error, size_t n) {
    if (h.qnnz) {
        fail(error, n, "HPR-LP supports LPs only; BQP has a quadratic objective");
        return false;
    }
    if (h.sense != 1) {
        fail(error, n, "HPR-LP BQP reader requires minimization; normalize a maximization objective explicitly");
        return false;
    }
    // HPR-LP evaluates m+1 and n+1 in signed int arithmetic internally.
    if (!h.rows || !h.cols || !h.nnz || h.rows >= INT_MAX ||
        h.cols >= INT_MAX) {
        fail(error, n, "BQP requires positive rows/columns/nnz and rows/columns below INT32_MAX");
        return false;
    }
    return true;
}
}

extern "C" LP_info_cpu *create_model_from_bqp(
    const char *path, HPRLP_FLOAT *read_time_out, uint64_t limit,
    char *error, size_t error_size) {
    ReadTimer timer{read_time_out};
    if (error && error_size) error[0] = '\0';
    if (!path) { fail(error, error_size, "null BQP path"); return nullptr; }
    try {
        bqp_info info{};
        char detail[512]{};
        if (bqp_read_info(path, &info, detail, sizeof detail)) {
            fail(error, error_size, detail); return nullptr;
        }
        if (!supported(info, error, error_size)) return nullptr;
        BqpOwner owner;
        if (bqp_load(path, &owner.model, limit, detail, sizeof detail)) {
            fail(error, error_size, detail); return nullptr;
        }
        // Recheck the header returned by the actual load, not just the preflight.
        const auto &h = owner.model.info;
        if (!supported(h, error, error_size)) return nullptr;
        // The decoder already checked offsets <= nnz <= INT64_MAX and IDs
        // < rows < INT32_MAX. C++ permits access through the corresponding
        // signed type, so borrow these buffers without duplicating huge arrays.
        static_assert(std::is_same<std::make_unsigned<int>::type, uint32_t>::value,
                      "BQP requires 32-bit int IDs");
        static_assert(std::is_same<std::make_unsigned<int64_t>::type, uint64_t>::value,
                      "BQP requires corresponding signed/unsigned offsets");
        const auto *pointers = static_cast<const int64_t *>(owner.model.array[BQP_AP]);
        const int *indices = nullptr;
        std::vector<int> converted_indices;
        if (h.a_index_bytes == 4) {
            indices = static_cast<const int *>(owner.model.array[BQP_AI]);
        } else {
            converted_indices.resize(h.nnz);
            const auto *wide = static_cast<const uint64_t *>(owner.model.array[BQP_AI]);
            for (uint64_t k = 0; k < h.nnz; ++k)
                converted_indices[k] = static_cast<int>(wide[k]);
            indices = converted_indices.data();
        }
        auto values = [&](unsigned array) {
            return static_cast<const HPRLP_FLOAT *>(owner.model.array[array]);
        };
        auto *model = create_model_from_arrays64_with_obj_constant(
            static_cast<int64_t>(h.rows), static_cast<int64_t>(h.cols), static_cast<int64_t>(h.nnz),
            pointers, indices, values(BQP_AX),
            values(BQP_RL), values(BQP_RU), values(BQP_XL), values(BQP_XU),
            values(BQP_C), h.objective_offset, true);
        if (!model) fail(error, error_size, "HPR-LP model construction failed");
        return model;
    } catch (const std::exception &e) {
        fail(error, error_size, e.what()); return nullptr;
    } catch (...) {
        fail(error, error_size, "unexpected error creating HPR-LP model"); return nullptr;
    }
}
