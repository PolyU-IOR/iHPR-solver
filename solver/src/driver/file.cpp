// Only a declined input can cross to general MPS. Keep this scope alive through verification.
#include "../api/lp/file.hpp"
#include "../lp/presolve/row_sparsify_device.h"
#include "../common/lp_clock.h"
#include "../common/certificate.hpp"
#include "../reporting/timing.hpp"
#include "../io/lp_format.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ihpr {
using Clock = std::chrono::steady_clock;

static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

FileSolution::FileSolution(const char *file, CCGPUSettings s, bool allow_general,
                           HPRLP_parameters options, PriceFormat requested) : format(requested) {
    const auto start = Clock::now();
    if (!file || !(s.tol > 0) || !(s.seconds > 0) || !std::isfinite(s.tol) || !std::isfinite(s.seconds) ||
        s.max_iterations <= 0)
        throw std::invalid_argument("invalid file solve settings");
    ihpr_time::route("format_guard");
    fallback = other_format(file);
    std::unique_ptr<LP_info_cpu, decltype(&free_model)> model(nullptr, free_model);
    if (!fallback && elapsed(start) < s.seconds) {
        auto tick = Clock::now();
        model.reset(create_model_from_mps(file));
        load_s = elapsed(tick);
        if (!model || !model->A) fallback = "unsupported_lp_input";
    }
    if (elapsed(start) >= s.seconds) {
        dispatch_s = elapsed(start) - load_s;
        code = general.code = HPRQP_STATUS_TIME_LIMIT;
        std::strcpy(lp.status, "TIME_LIMIT");
        return;
    }
    if (fallback) {
        ihpr_time::route(allow_general?"general_fallback":"unsupported");
        dispatch_s = elapsed(start);
        if(auto c=ihpr_console::active){c->fallback=fallback;c->dispatch=dispatch_s;}
        if (!allow_general || format==PriceFormat::Extended) {
            code = HPRQP_STATUS_NOT_IMPLEMENTED;
            return;
        }
        model.reset(); // Release a rejected parse before constructing the general model.
        CCGPU *raw = nullptr;
        const auto limit = s.seconds;
        code = cc_gpu_open(file, &raw);
        device.reset(raw);
        if (code == HPRQP_STATUS_OK) {
            s.seconds -= elapsed(start);
            code = s.seconds > 0 ? cc_gpu_solve(raw, &s, &general) : HPRQP_STATUS_TIME_LIMIT;
        }
        if (elapsed(start) >= limit) code = HPRQP_STATUS_TIME_LIMIT;
        general.code = code;
        certificate=general.certificate;
        return;
    }
#include "../lp/dispatch/file_solve.inc"
#include "../lp/verification/file_point.inc"
    call_s = elapsed(tick);
    upload_s = timing.upload_seconds();
    device_s = timing.solve_seconds();
    if (upload_s >= 0.)
        pre_upload_work = dispatch_s + std::chrono::duration<double>(timing.begin-tick).count();
    recovered_ns = ihpr_time::ns(timing.point);
    if(ihpr_console::active)ihpr_console::active->clock=nullptr;
#include "../lp/verification/file_status.inc"
}

#include "../api/file_result.inc"

#include "../io/write_lp.inc"
}
