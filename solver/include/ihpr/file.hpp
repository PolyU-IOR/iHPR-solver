#pragma once
#include "solver.h"
#include "lp.h"
#include "lp_diagnostics.hpp"
#include <memory>

namespace ihpr {
enum class PriceFormat { FP64, Extended };
// Single-use file solve. The LP member is the unmodified, owning HPR-LP
// result. General results retain the ordinary iHPR device handle.
struct FileSolution {
    HPRLP_results lp{};
    ihpr_price::Report prices{};
    PriceFormat format;
    HPRLP_lifted lifted{};
    double stop() const { return lifted.error(); }
    extended::Check verification{};
    double verification_s=0.;
    CCGPUReport general{};
    IHPRCertificate certificate{};
    std::unique_ptr<CCGPU, decltype(&cc_gpu_close)> device{nullptr, cc_gpu_close};
    const char *fallback = nullptr;
    size_t n = 0, m = 0, nnz = 0;
    double dispatch_s = 0, load_s = 0, call_s = 0;
    double upload_s = -1, device_s = -1, pre_upload_work = -1;
    long long recovered_ns = 0;
    HPRQPStatus code = HPRQP_STATUS_INVALID_ARGUMENT;
    FileSolution(const char *file, CCGPUSettings settings, bool allow_general,
                 HPRLP_parameters options = {}, PriceFormat prices = PriceFormat::FP64);
    ~FileSolution();
    FileSolution(const FileSolution &) = delete;
    FileSolution &operator=(const FileSolution &) = delete;
    bool recovered() const;
    // The full bound price is lp.z plus every signed term on that column.
    // lp.status and lp.residuals refer only to the base FP64 arrays.
    const std::vector<ihpr_price::Term> &price_terms() const;
    HPRQPStatus save(const char *output) const;
};
}
