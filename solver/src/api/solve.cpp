#include "file_call.hpp"
#include <cctype>
#include <chrono>
#include <cmath>
#include <exception>

namespace ihpr::detail {
namespace {
bool suffix(const std::string& path, const char* ext) {
    if (path.size() < 4) return false;
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned char c = path[path.size() - 4 + i];
        if (std::tolower(c) != ext[i]) return false;
    }
    return true;
}

void dispatch(FileCall& call) {
    const auto family = call.family;
    const auto& o = call.options;
    auto& r = call.result;
    auto reject = [&](CallStatus code, const char* message) {
        r.call = code;
        r.message = message;
    };
    if (call.path.empty() || call.path.find('\0') != std::string::npos ||
        o.output.find('\0') != std::string::npos || o.mode.find('\0') != std::string::npos ||
        !std::isfinite(o.tolerance) || o.tolerance <= 0 ||
        !std::isfinite(o.seconds) || o.seconds <= 0 || o.max_iterations <= 0 ||
        o.log_level < 0 || o.log_level > 3 || o.log_interval < -1 ||
        (o.log_width != 0 && o.log_width < 24))
        return reject(CallStatus::InvalidArgument, "Invalid file name, limit or log setting");

    auto& mode = r.mode;
    mode = o.mode;
    switch (family) {
    case Family::Automatic:
        if (!mode.empty()) break;
        if (suffix(call.path, ".cbf")) mode = "hpr";
        else if (suffix(call.path, ".mps")) {
#ifdef CC_WITH_HPRLP
            mode = "gpu-auto-lp";
#else
            mode = "gpu";
#endif
        } else return reject(CallStatus::InvalidArgument, "Expected .mps or .cbf");
        break;
    case Family::LP:   if (mode.empty()) mode = "gpu-lp"; break;
    case Family::QP:
    case Family::QCQP: if (mode.empty()) mode = "gpu"; break;
    case Family::SOCP: if (mode.empty()) mode = "hpr"; break;
    default: return reject(CallStatus::InvalidArgument, "Unknown family");
    }
    const bool cone = mode == "hpr" || mode == "hpr-pure" || mode == "matrix-free";
    if (family != Family::Automatic && (family == Family::SOCP) != cone)
        return reject(CallStatus::InvalidArgument, "Mode and input family disagree");
#ifndef CC_WITH_HPRLP
    if (cone || mode == "gpu-lp" || mode == "gpu-auto-lp" ||
        mode == "gpu-lp-extended" || mode == "gpu-prefix" || mode == "gpu-metric")
        return reject(CallStatus::Unsupported, "Mode requires the full build");
#else
    if (cone) {
        ihpr_run_conic(call);
        return;
    }
#endif
    run_mps(call);
}
} // namespace

Result solve_file(const std::string& path, Family family, const Options& options) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    Result result;
    FileCall call{path, family, options, result};
    try {
        dispatch(call);
    } catch (const std::exception& e) {
        result.call = CallStatus::Failed;
        result.message = e.what();
    }
    result.timing.wall = std::chrono::duration<double>(Clock::now() - start).count();
    return result;
}
} // namespace ihpr::detail
