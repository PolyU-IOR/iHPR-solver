#pragma once
#include "../common/ihpr_clock.hpp"
#include "../common/ihpr_work.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ihpr_time {
inline long long ns(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}
struct Interval {
    Clock::time_point begin{},end{};
    double seconds() const { return (ns(end)-ns(begin))*1.e-9; }
    double overlap(const Interval &other) const {
        return std::max(0LL,ns(std::min(end,other.end))-ns(std::max(begin,other.begin)))*1.e-9;
    }
};

inline double primary_seconds(long long recovered, double upload, double device, double pre, double missing) {
    return pre >= 0. && upload >= 0. && device >= 0. && recovered > 0 ? pre + device : missing;
}

inline void display(long long recovered, double read, double upload, double context,
                    double overlap, double device, double pre, double total) {
    if(auto c=ihpr_console::active){
        c->solve=primary_seconds(recovered, upload, device, pre, ihpr_console::na);
        if(!c->detailed())return;
        c->note(ihpr_console::Text("  Timing details (s)"));
        c->timer("Read",read);c->timer("Upload",upload);
        c->timer("Presolve (included)",c->presolve);
        c->timer("Pre-upload work",pre);c->timer("Device",device);
        c->timer("Context",context);c->timer("Read overlap",overlap);
        c->timer("Legacy solve_s",total);
        static const char *names[]={"Structure","HPR","Newton","Interior point","Generation",
            "Analysis","Factorization","Linear solves","Scaling","Recovery","Verification","Price projection"};
        for(int i=0;i<Tasks;++i){
            const auto &v=work.task[i];
            if(v.calls||v.seconds)c->note(ihpr_console::Text("    %-23s %s   Count %lld",names[i],
                ihpr_console::seconds(v.seconds>0&&!work.error?v.seconds:-1.).v,v.calls));
        }
        if(work.rhs||work.newton_trials)c->note(ihpr_console::Text(
            "    Linear RHS %lld   Newton attempts %lld",work.rhs,work.newton_trials));
    }
}

// The external launcher supplies its CLOCK_MONOTONIC timestamp before
// exec. A direct library caller can subtract its own start from recovered_ns.
// Do not guess process startup from a timer inside main.
inline void print(long long recovered, double read, double upload, double context,
                  double overlap, double device, double pre=0.) {
    const char *text = std::getenv("IHPR_LAUNCH_NS");
    char *end = nullptr;
    long long launch = text ? std::strtoll(text,&end,10) : 0;
    if (!text || !end || *end || launch <= 0 || launch >= recovered) launch = 0;
    auto field = [](const char *name,double seconds) {
        if (std::isfinite(seconds) && seconds >= 0.) std::printf(",\"%s\":%.17g",name,seconds);
        else std::printf(",\"%s\":null",name);
    };
    std::printf(",\"solve_clock\":\"launch_to_recovered_device_less_exclusive_read_and_upload\""
                ",\"launch_ns\":%lld,\"recovered_ns\":%lld",launch,recovered);
    field("read_s",read);
    field("read_overlap_s",overlap);
    field("context_s",context);
    field("upload_s",upload);
    field("device_s",device);
    field("read_time",read);
    field("upload_time",upload);
    field("pre_upload_work",pre);
    field("solve_time",primary_seconds(recovered, upload, device, pre, -1.));
    std::printf(",\"primary_clock\":\"device_plus_pre_upload_work\"");
    report();
    double total = launch && upload >= 0. && device >= 0.
        ? (recovered-launch)*1.e-9 - (read-overlap) - upload : -1.;
    field("solve_s",total);
    display(recovered,read,upload,context,overlap,device,pre,total);
}
} // namespace ihpr_time
