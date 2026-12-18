#pragma once
#include "ihpr_clock.hpp"
#include "../reporting/ihpr_console.hpp"
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Per-thread telemetry for the file drivers. The core timer never sums
// these overlapping spans. Fine profiling is opt-in and excluded from scoring.
namespace ihpr_time {
enum Task { Structure, HPR, Newton, Interior, Exchange, Analysis, Factor, Linear,
            Scaling, Recovery, Verify, Projection, Tasks };
struct Total { long long calls=0; double seconds=0.; int depth=0; };
struct Work {
    Total task[Tasks]{};
    const char *path[96]{};
    unsigned used=0, dropped=0;
    int rows=-1, cols=-1;
    long long nnz=-1, rhs=0, newton_trials=0;
    bool profile=false, error=false;
};
inline thread_local Work work;
inline void reset() {
    work=Work{};
    const char *flag=std::getenv("IHPR_PROFILE");
    work.profile=flag && !std::strcmp(flag,"1");
}
inline void route(const char *label) {
    if(ihpr_console::active)ihpr_console::change(label);
    if(work.used<sizeof(work.path)/sizeof(*work.path)) work.path[work.used++]=label;
    else ++work.dropped;
}
inline void reduced(int m,int n,long long nnz) {
    work.rows=m; work.cols=n; work.nnz=nnz;
    if(ihpr_console::active)ihpr_console::active->reduced={m,n,nnz};
}
inline void sync() {
    if(cudaDeviceSynchronize()!=cudaSuccess) work.error=true;
}
struct Span {
    Total &total;
    bool outer, detailed;
    Clock::time_point t{};
    explicit Span(Task op,long long count=1,bool fine=false,long long rhs=1)
      : total(work.task[op]),outer(total.depth++==0),detailed(fine) {
        total.calls+=count;
        if(op==Linear)work.rhs+=rhs;
        if(!outer || (fine&&!work.profile))return;
        if(work.profile)sync();
        t=Clock::now();
    }
    void end() {
        if(!outer)return;
        if(!detailed||work.profile) {
            if(work.profile)sync();
            total.seconds+=std::chrono::duration<double>(Clock::now()-t).count();
        }
        outer=false;
        // LP interior methods already count the outer step on the host.
        if(&total==&work.task[Interior]&&ihpr_console::active&&ihpr_console::active->lp_driver)
            ihpr_console::active->sample("IPM",total.calls);
    }
    ~Span(){end();--total.depth;}
    Span(const Span&)=delete;
};
template<class F> inline auto measure(Task op,F f,long long rhs=1) {
    Span span(op,1,true,rhs);
    return f();
}
template<class F> inline bool attempt(const char *name,F f) {
    route(name);
    return f();
}
inline void report() {
    static const char *keys[]={"structural","hpr","newton","interior_point","generation",
        "analysis","factorization","linear_solve","scaling","recovery","verification","price_projection"};
    std::printf(",\"profile\":%s,\"profiling_error\":%s,\"attempts\":[",
        work.profile?"true":"false",work.error?"true":"false");
    for(unsigned i=0;i<work.used;++i)std::printf("%s\"%s\"",i?",":"",work.path[i]);
    std::printf("],\"omitted_attempts\":%u,\"linear_rhs\":%lld,\"newton_trials\":%lld",
                work.dropped,work.rhs,work.newton_trials);
    if(work.rows>=0)
        std::printf(",\"reduced_rows\":%d,\"reduced_cols\":%d,\"reduced_nnz\":%lld",
                    work.rows,work.cols,work.nnz);
    std::printf(",\"work\":{");
    bool first=true;
    for(int k=0;k<Tasks;++k) {
        const auto &v=work.task[k];
        if(!v.calls&&!v.seconds)continue;
        std::printf("%s\"%s\":{\"count\":%lld,\"seconds\":",first?"":",",keys[k],v.calls);
        if(v.seconds>0&&!work.error)std::printf("%.17g",v.seconds);
        else std::printf("null");
        std::printf("}");
        first=false;
    }
    std::printf("}");
}
} // namespace ihpr_time
