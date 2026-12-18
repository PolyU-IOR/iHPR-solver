// Included by the optional LP-enabled frontend. The strict certificate is
// evaluated independently. A native success never asserts an iHPR check.
#ifdef IHPR_FILE_API
#include <iostream>
namespace {
// The LP implementation changes std::cout while producing its native rows.
// Use its existing filter and restore the caller's format on every exit.
struct FileLog {
    bool previous = ihpr::detail::unified_lp_log;
    std::ios::fmtflags flags = std::cout.flags();
    std::streamsize precision = std::cout.precision(), width = std::cout.width();
    char fill = std::cout.fill();

    FileLog() { ihpr::detail::unified_lp_log = true; }
    ~FileLog() {
        ihpr::detail::unified_lp_log = previous;
        std::cout.flags(flags);
        std::cout.precision(precision);
        std::cout.width(width);
        std::cout.fill(fill);
    }
};
}
#endif

int lp_main(const char *mode, const char *path, CCGPUSettings settings, const char *output,
            ihpr::detail::FileCall* api) {
#ifdef IHPR_FILE_API
    FileLog log;
#endif
    using Clock = std::chrono::steady_clock;
    auto init = Clock::now();
    auto gpu = uuid();
    if (cudaFree(nullptr) != cudaSuccess) throw std::runtime_error("CUDA initialization failed");
    double context = std::chrono::duration<double>(Clock::now()-init).count();
    bool automatic = !std::strcmp(mode, "gpu-auto-lp");
    bool xp=!std::strcmp(mode,"gpu-lp-extended");
    ihpr::FileSolution s(path,settings,automatic,{},
                         xp?ihpr::PriceFormat::Extended:ihpr::PriceFormat::FP64);
    auto tick = Clock::now();
    if (output && (s.recovered()||ihpr_certify::found(s.certificate)) && s.save(output) != HPRQP_STATUS_OK)
        throw std::runtime_error("certificate output failed");
    double save_s = std::chrono::duration<double>(Clock::now() - tick).count();
    if (s.fallback && automatic) {
        s.general.context_s += context;
        receipt(gpu, s.general, api, mode, s.fallback, s.dispatch_s);
        return 0;
    }
#include "../src/reporting/lp_console.inc"
    return s.code == HPRQP_STATUS_NOT_IMPLEMENTED ? 3 : 0;
}
