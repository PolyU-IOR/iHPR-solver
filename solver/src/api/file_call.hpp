#pragma once
#include "../../include/ihpr/ihpr.hpp"
#include "../reporting/timing.hpp"

namespace ihpr::detail {

// Borrowed only for one synchronous file call. Copy final values before any
// pointer in the console report can outlive its model, session or workspace.
struct FileCall {
    const std::string& path;
    Family family;
    const Options& options;
    Result& result;

    const char* output() const {
        return options.output.empty() ? nullptr : options.output.c_str();
    }
    ihpr_console::Options logging() const {
        return {options.log_level, options.log_interval,
                options.log_width ? options.log_width : ihpr_console::columns()};
    }
    void clocks(long long recovered, double read, double upload, double context,
                double overlap, double device, double pre) {
        auto& t = result.timing;
        t.recovered_ns = recovered;
        if (read >= 0.) t.read = read;
        if (upload >= 0.) t.upload = upload;
        if (context >= 0.) t.context = context;
        if (overlap >= 0.) t.overlap = overlap;
        if (recovered > 0 && device >= 0.) t.device = device;
        if (pre >= 0.) t.pre_upload_work = pre;
        // A partial observation leaves the previous API value untouched.
        if (recovered > 0 && upload >= 0. && device >= 0. && pre >= 0.) t.solve = pre + device;
        ihpr_time::display(recovered, read, upload, context, overlap, device, pre, -1.);
    }

    static CallStatus call_status(const std::string& status) {
        if (status == "NOT_IMPLEMENTED") return CallStatus::Unsupported;
        if (status == "INVALID_ARGUMENT") return CallStatus::InvalidArgument;
        if (status == "ALLOCATION_FAILED" || status == "ERROR" || status == "UNKNOWN")
            return CallStatus::Failed;
        return CallStatus::Ok;
    }

    static Artifact saved_kind(const ihpr_console::Result& out, bool extended) {
        if (out.ray) return Artifact::Direction;
        if (out.witness.multiplier || out.witness.direction) return Artifact::UnitCertificate;
        return extended ? Artifact::ExtendedPoint : Artifact::Point;
    }

    void finish(const ihpr_console::Result& out, bool saved, bool extended = false) {
        auto& r = result;
        r.status = out.status && *out.status ? out.status : "UNKNOWN";
        r.route = out.route ? out.route : "none";
        if (r.finish.empty()) r.finish = r.route;
        r.examined = out.examined;
        r.passed = out.passed;
        r.candidate = out.candidate;
        r.certificate = out.witness;
        r.direction = out.ray;
        const auto& v = out.v;
        r.metrics = {v.p, v.d, v.rp, v.ap, v.rd, v.ad, v.gap};
        auto& counts = r.work;
        counts.hpr = out.hpr;
        counts.newton = out.newton;
        counts.generation = out.generation;
        counts.projection = out.projection;
        counts.trials = out.trials;
        counts.factorizations = out.factors;
        counts.linear_solves = out.linear;
        const auto& trace = ihpr_time::work;
        counts.interior = trace.task[ihpr_time::Interior].calls;
        counts.rhs = trace.rhs;
        for (unsigned i = 0; i < trace.used; ++i) counts.attempts.emplace_back(trace.path[i]);
        counts.omitted_attempts = trace.dropped;
        if (saved && output()) {
            r.output = options.output;
            r.artifact = saved_kind(out, extended);
        }
        r.call = call_status(r.status);
    }
};
int run_mps(FileCall& call);
} // namespace ihpr::detail

// The conic module and the QP bridge each own CUDA definitions. The shared
// conic module exports only this entry, keeping the two link namespaces apart.
extern "C" int ihpr_run_conic(ihpr::detail::FileCall& call);
