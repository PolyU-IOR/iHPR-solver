#pragma once
#include "../../common/ihpr_work.hpp"
#include "../../common/ihpr_clock.hpp"
#include "../../gpu/memory/pool.cuh"
#include "../../numerics/metric.cuh"
#include "../../model/cbf.hpp"
#include <cudss.h>
#include <omp.h>
#include <memory>
namespace conic {
using gd::cuda_ok;
struct CSR {int n,*row,*col; double *val;};
inline void dss(cudssStatus_t status){
    if(status!=CUDSS_STATUS_SUCCESS)
        throw std::runtime_error("cuDSS status "+std::to_string(int(status)));
}
namespace nt {
struct Step {double primal,dual,center;};
struct Slice {
    Group *g;
    double *u,*v,*du,*dv,*d,*f,*target;
    Step *step;
};
class Batch {
    struct Data;
    std::unique_ptr<Data> mem;
public:
    Slice s;
    Batch(gd::Pool&,int,int,int*);
    ~Batch();
    void right(bool);
    void limit(bool);
};
}
class Factor {
    struct State;
    std::unique_ptr<State> q;
public:
    Factor();
    ~Factor();
    void setup(int,const std::vector<int>&,const std::vector<int>&,
               CSR,double*,double*,gd::Pool&,bool);
    void factor();
    void solve();
};
struct Direct {
    cudssHandle_t handle=nullptr;
    cudssConfig_t config=nullptr;
    cudssData_t data=nullptr;
    cudssMatrix_t matrix=nullptr,x=nullptr,b=nullptr;
    void execute(cudssPhase_t phase){
        ihpr_time::Span span(phase==CUDSS_PHASE_ANALYSIS ? ihpr_time::Analysis :
            phase==CUDSS_PHASE_SOLVE ? ihpr_time::Linear : ihpr_time::Factor,1,true);
        dss(cudssExecute(handle,phase,config,data,matrix,x,b));
    }
    void analyze(CSR a,int nnz,double *out,double *rhs,int refinements=0){
        dss(cudssCreate(&handle)); dss(cudssConfigCreate(&config));
        const char *mt=std::getenv("CUDSS_THREADING_LIB");
#ifdef CC_CUDSS_MT
        if(!mt)mt=CC_CUDSS_MT;
#endif
        if(mt&&*mt){
            int threads=omp_get_max_threads();
            dss(cudssSetThreadingLayer(handle,mt));
            dss(cudssConfigSet(config,CUDSS_CONFIG_HOST_NTHREADS,&threads,sizeof(threads)));
        }
        dss(cudssConfigSet(config,CUDSS_CONFIG_IR_N_STEPS,&refinements,sizeof(int)));
        dss(cudssDataCreate(handle,&data));
        dss(cudssMatrixCreateCsr(&matrix,a.n,a.n,nnz,a.row,nullptr,a.col,a.val,
#if CUDSS_VERSION_MAJOR >= 1
            CUDA_R_32I,
#endif
            CUDA_R_32I,CUDA_R_64F,CUDSS_MTYPE_SYMMETRIC,CUDSS_MVIEW_LOWER,CUDSS_BASE_ZERO));
        auto vec=[&](cudssMatrix_t *m,double *v){
            dss(cudssMatrixCreateDn(m,a.n,1,a.n,v,CUDA_R_64F,CUDSS_LAYOUT_COL_MAJOR));
        };
        vec(&b,rhs);vec(&x,out);
        execute(CUDSS_PHASE_ANALYSIS);
        // Leave headroom for the RHS, refinement and allocator fragmentation.
        // Some reorderings do not expose a peak estimate. Fill still bounds
        // the storage needed for the nonzero factor values from below.
        int64_t fill=0,mem[16]={};
        size_t bytes=0,free=0,total=0;
        if(cudssDataGet(handle,data,CUDSS_DATA_LU_NNZ,&fill,sizeof(fill),&bytes)!=CUDSS_STATUS_SUCCESS)fill=0;
        if(cudssDataGet(handle,data,CUDSS_DATA_MEMORY_ESTIMATES,mem,sizeof(mem),&bytes)!=CUDSS_STATUS_SUCCESS)mem[1]=0;
        cuda_ok(cudaMemGetInfo(&free,&total));
        if(std::getenv("CONIC_TRACE"))fprintf(stderr,"Rows %d, entries %d, symbolic fill %lld, peak %lld, free %zu\n",
            a.n,nnz,(long long)fill,(long long)mem[1],free);
        auto limit=int64_t(free-free/4);
        need(fill<=limit/8 && mem[1]<=limit,"insufficient factorization memory");
    }
    ~Direct(){
        if(b)cudssMatrixDestroy(b);
        if(x)cudssMatrixDestroy(x);
        if(matrix)cudssMatrixDestroy(matrix);
        if(data)cudssDataDestroy(handle,data);
        if(config)cudssConfigDestroy(config);
        if(handle)cudssDestroy(handle);
    }
};
}
