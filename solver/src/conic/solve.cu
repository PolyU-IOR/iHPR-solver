// Keep the clock and report shared by all attempts. The original Audit
// precedes equilibration. Only an eligible phase may consume the remainder.
#include <cstdlib>
#include <cstring>
#include <string>
#include <future>
#include <utility>
#include <omp.h>
#include "corrections/section.cuh"
#include "../../include/ihpr/version.h"
#include "../api/file_call.hpp"
#include "scaling/scaling.cuh"
#include "verification/ray.hpp"
#include "../common/certificate.hpp"

using namespace conic;
namespace {
#include "../../app/conic_values.inc.cu"
#include "presolve/unit_screen.inc.cu"
}
static int solve_conic(const std::string& mode, const char* file, const char* output,
                       const Options& opts, ihpr_console::Console& console,
                       ihpr::detail::FileCall* api) {
    bool observed = false, saved = false;
    auto start=Clock::now();
    int nt=omp_get_max_threads();
    double read=0;
    ihpr_time::Interval reading,context,preparing;
    bool automatic=mode!="matrix-free", correct=mode=="hpr";
#include "state/session.inc.cu"
    auto unit=unit_proof(data,opts.tol);
    bool certified=ihpr_certify::found(unit);
    if(certified){
        cuda_ok(cudaDeviceSynchronize());
        timing.recovered();
        report.route="unit_certificate";
        report.status=ihpr_certify::status(unit);
    }
    if(!certified && correct && opts.maxiter>=64 && elapsed(start)<opts.seconds){
        ray::Search search(data);
        if(search.prepare()){
            // A rejected direction still spends elapsed time and iterations.
            ihpr_time::route("recession_search");
            console.suspended=true;
            auto t=Clock::now();
#include "presolve/direction.inc.cu"
            if(certified){
                ihpr_time::route("dual_infeasibility_verified");
                report.route="recession_direction";
                report.status="DUAL_INFEASIBLE";
            }else{
                ihpr_time::route("direction_rejected");
                report.status="NUMERICAL_ERROR";
                report.route="none";report.check={};
                p=upload(data,graph,pool);
            }
            if(report.solve==0.)report.solve=std::max(0.,elapsed(t)-report.analysis);
        }
    }
    if(!certified){
        // Keep the futures alive until all phases finish using data and graph.
        bool qr=automatic&&has_section(data);
        std::future<Border> border;
        std::future<Pattern> pattern;
#include "dispatch/selection.inc.cu"
        Audit check(p,pool,2*data.edges.size(),opts.tol);
        auto verify=[&](State s){
            ihpr_time::Span span(ihpr_time::Verify);
            observed=true;
            return check.eval(s);
        };
        // A rejected phase still contributes its work and elapsed time.
        auto phase=[&](const char *name,auto run,int ceiling){
            if(!strcmp(report.status,"OPTIMAL")||report.iter>=opts.maxiter||elapsed(start)>=opts.seconds)return;
#include "dispatch/phase.inc.cu"
        };
        // A one-line stage record is useful when the caller stops a long trial.
        if(p.tiles&&correct&&console.detailed())fprintf(stderr,"HPR tiled groups %d, nnz %zu\n",p.tiles,data.edges.size());
        if(qr)phase("section",[&](Options o,Report& r){section(data,p,check,o,r);},32768);
        if(strcmp(report.status,"OPTIMAL")&&report.iter<opts.maxiter&&elapsed(start)<opts.seconds){
            {
                ihpr_time::Span span(ihpr_time::Scaling);
                equilibrate(p,pool);
                cuda_ok(cudaDeviceSynchronize());
            }
            if(automatic){
                phase(border.valid()?"dense":"sparse",[&](Options o,Report& r){
                    if(p.tiles&&correct)o.verbose=true;
                    if(border.valid())hpr::scaled<Dense>(data,std::ref(border),p,o,r,start,verify,{},correct);
                    else hpr::scaled<Linear>(data,std::ref(pattern),p,o,r,start,verify,{},correct);
                },8192);
            }
            phase("matrix_free",[&](Options o,Report& r){hpr::solve(data,p,o,r,start,verify);},INT_MAX);
        }
        cuda_ok(cudaDeviceSynchronize());
        timing.recovered();
        if (output && check.available) {
            check.save(output, data.q.data());
            saved = true;
        }
    } else if (output) {
        if (ihpr_certify::found(unit)) need(ihpr_certify::save(output, unit), "cannot save proof");
        else ray::save(output, direction);
        saved = true;
    }
    report.setup=std::max(0.,elapsed(start)-report.analysis-report.solve);
    if(elapsed(start)>=opts.seconds)report.status="TIME_LIMIT";
    else if(!certified&&strcmp(report.status,"OPTIMAL")&&report.iter>=opts.maxiter)report.status="MAX_ITER";
#include "../reporting/conic_receipt.inc.cu"
}

#ifdef IHPR_FILE_API
extern "C" int ihpr_run_conic(ihpr::detail::FileCall& call) {
    ihpr_time::reset();
    const auto& o = call.options;
    const auto& mode = call.result.mode;
    Options opts{o.tolerance, o.seconds, o.max_iterations, std::getenv("CONIC_TRACE") != nullptr};
    ihpr_console::Console console(call.path.c_str(), opts.tol, opts.seconds, call.output(), call.logging());
    console.family = "SOCP";
    console.algorithm = mode == "hpr" ? "HPR + Newton correction" : mode.c_str();
    return solve_conic(mode, call.path.c_str(), call.output(), opts, console, &call);
}
#else
int main(int argc,char **argv)try{
#include "../../app/conic_options.inc.cu"
}catch(std::exception &e){fprintf(stderr,"conic solver: %s\n",e.what());return 2;}
#endif
