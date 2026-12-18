// One MPS driver for command-line and file API callers.
#include "../src/api/file_call.hpp"
#include "../include/ihpr/qp.h"
#include "../src/common/certificate.hpp"
#ifdef CC_WITH_HPRLP
#include "../src/api/lp/file.hpp"
#endif
#include "../include/ihpr/version.h"
#include <cuda_runtime.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
namespace {
std::string uuid(){
    int n=0;cudaDeviceProp p{};
    if(cudaGetDeviceCount(&n)!=cudaSuccess||n<1||cudaGetDeviceProperties(&p,0)!=cudaSuccess)
        throw std::runtime_error("CUDA device unavailable");
    if(ihpr_console::active)ihpr_console::active->device=ihpr_console::label(p.name);
    char u[48]="GPU-";size_t i=4;
    for(int k=0;k<16;k++){
        if(k==4||k==6||k==8||k==10)u[i++]='-';
        i+=std::snprintf(u+i,sizeof(u)-i,"%02x",(unsigned char)p.uuid.bytes[k]);
    }
    return u;
}
#ifndef IHPR_FILE_API
double positive(const char *s){
    char *tail=nullptr;errno=0;
    double v=strtod(s,&tail);
    if(errno||tail==s||*tail||!std::isfinite(v)||v<=0)throw std::runtime_error("bad positive value");
    return v;
}
#endif
#include "../src/driver/mps_modes.inc"
#include "../src/reporting/mps_receipt.inc"
}
#ifdef CC_WITH_HPRLP
#include "lp.inc"
#endif
static int solve_mps(const MpsMode& mode, const char* file, const char* output,
                     CCGPUSettings s, ihpr::detail::FileCall* api) {
    const auto method = mode.method;
    ihpr_console::Console console(file, s.tol, s.seconds, output,
                                  api ? api->logging() : ihpr_console::Options::env());
    console.algorithm = method == CC_MAP_HPR ? "HPR + Newton correction" : mode.requested;
#ifdef CC_WITH_HPRLP
    if (mode.prefix) s.adaptive = 1;
    if (mode.file_lp) return lp_main(mode.requested, file, s, output, api);
#endif
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    const double limit=s.seconds;
    auto remaining=[&](){return limit-std::chrono::duration<double>(Clock::now()-start).count();};
    CCGPU *g=nullptr;
    auto code=cc_gpu_open(file,&g);
    std::unique_ptr<CCGPU,decltype(&cc_gpu_close)> guard(g,cc_gpu_close);
    CCGPUReport report{};
    if(code==HPRQP_STATUS_OK){
        const char *timing=std::getenv("HPRQP_PROFILE_SETUP");
        s.seconds=remaining();
        code=s.seconds>0?cc_gpu_solve_map(g,&s,method,1.,timing&&!strcmp(timing,"1"),&report)
                        :HPRQP_STATUS_TIME_LIMIT;
        if(output&&(report.checked||ihpr_certify::found(report.certificate))&&cc_gpu_save(g,output)!=HPRQP_STATUS_OK)
            throw std::runtime_error("certificate output failed");
        if(remaining()<=0)code=HPRQP_STATUS_TIME_LIMIT;
    }
    report.code=code;
    receipt(uuid(), report, api);
    return 0;
}

#ifdef IHPR_FILE_API
int ihpr::detail::run_mps(FileCall& input) {
    ihpr_time::reset();
    const MpsMode mode(input.result.mode.c_str());
    if (!mode.valid) {
        input.result.call = CallStatus::InvalidArgument;
        input.result.message = "Unknown MPS mode";
        return 2;
    }
#ifndef CC_WITH_HPRLP
    if (input.family == Family::LP) {
        input.result.call = CallStatus::Unsupported;
        input.result.message = "LP requires the full build";
        return 2;
    }
#endif
    const auto& o = input.options;
    CCGPUSettings s{o.tolerance, o.seconds, o.max_iterations, int(mode.method == CC_MAP_HPR)};
    return solve_mps(mode, input.path.c_str(), input.output(), s, &input);
}
#else
int main(int argc, char** argv) try {
    ihpr_time::reset();
    if (argc == 2 && !strcmp(argv[1], "--version")) { puts(IHPR_LABEL); return 0; }
    if (argc == 2 && !strcmp(argv[1], "--device")) { puts(uuid().c_str()); return 0; }
    const MpsMode mode(argc > 1 ? argv[1] : "");
    if ((argc != 6 && argc != 7) || !mode.valid) {
#ifdef CC_WITH_HPRLP
        fprintf(stderr,"Additional modes: gpu-lp, gpu-lp-extended, gpu-auto-lp and gpu-prefix\n");
#endif
        fprintf(stderr,"usage: %s gpu|gpu-hpr|gpu-plain|gpu-d1|gpu-d2|gpu-d1-sgs|gpu-d2-sgs|gpu-d1-block|gpu-d1-scaled|gpu-p1"
#ifdef CC_DIRECT
                "|gpu-metric"
#endif
                " model.mps tolerance seconds max_iterations [certificate]\n",argv[0]);
        return 2;
    }
    double steps = positive(argv[5]);
    if (steps > INT_MAX || int(steps) != steps) throw std::runtime_error("bad step limit");
    CCGPUSettings s{positive(argv[3]), positive(argv[4]), int(steps), int(mode.method == CC_MAP_HPR)};
    return solve_mps(mode, argv[2], argc == 7 ? argv[6] : nullptr, s, nullptr);
} catch (const std::exception& e) {
    fprintf(stderr, "iHPR: %s\n", e.what());
    return 2;
}
#endif
