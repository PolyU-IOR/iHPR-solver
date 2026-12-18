// GPU-only bounded float64 divisors matching the frozen sparse CPU registry.
// Included only by scaling.cu; native scaling kernels remain unchanged.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <climits>
#include <new>
#include <vector>
#include <optional>
#include <cub/device/device_scan.cuh>
#include "rms_policy.h"
#include "../../common/scope_exit.h"

namespace structure_rms {
struct Descriptor { const char *id; int family; bool cr; bool pc; const char *sha; const char *json; };
static const Descriptor descriptors[] = {
    {"aug_rms10_pc1_bc", 5, false, true, "6e0ca97749f17111c5c0af5a0ff48c4d3d6702de185ec3b5a2e63ba6a0921645", R"HPRDESC({"bc":"native GPU after factors","box_bisection_steps":40,"box_regularization":0.01,"external_stage_log_bound":18.420680743952367,"factor_floor":1e-15,"factor_orientation":"divisors","family":"aug_rms10","iterations":{"aug_rms10":10,"aug_ruiz10":10,"box_l2_20":20,"cr20":20,"l2_ruiz10":10,"rms10":10,"sinkhorn20":20},"kind":"external","method_config_id":"aug_rms10_pc1_bc","native_flags":{"use_CR_scaling":false,"use_Pock_Chambolle_scaling":false,"use_Ruiz_scaling":false,"use_bc_scaling":true},"norm_degree":"nonzero stored entries","schema_version":1,"stages":["aug_rms10","pc_alpha1"],"stored_entries":"duplicates preserved"})HPRDESC"}
};
constexpr double bound = 18.420680743952367; // log(1e8)
constexpr double floor_log = -34.538776394910684; // log(1e-15)
constexpr double cr_bound = 69.07755278982137; // log(1e30)
constexpr double log_two = 0.6931471805599453;
constexpr int threads = 256;
constexpr int ordered_long_row_threshold=1024;
inline int blocks(int n) { return hprlp::rms::launch_blocks(n, threads); }

// Views carry pointers only. Sparse matrices, bounds and objectives stay on GPU.
struct Matrix {
    int rows;
    const int *ptr, *idx;
    const std::int64_t *ptr64, *idx64;
    HPRLP_FLOAT *value;
    __device__ std::int64_t start(int row) const { return ptr64 ? ptr64[row] : ptr[row]; }
    __device__ std::int64_t end(int row) const { return ptr64 ? ptr64[row+1] : ptr[row+1]; }
    __device__ int col(std::int64_t k) const { return static_cast<int>(idx64 ? idx64[k] : idx[k]); }
};
inline Matrix view(sparseMatrix *a) {
    return {a->row, a->rowPtr, a->colIndex, a->rowPtr64, a->colIndex64, a->value};
}
struct Storage {
    HPRLP_FLOAT *p;
    explicit Storage(std::size_t n, bool initialize=true) : p(nullptr) {
        CUDA_CHECK(cudaMalloc(&p, std::max<std::size_t>(1,n)*sizeof(HPRLP_FLOAT)));
        auto rollback = hprlp::make_scope_exit([&] { cudaFree(p); p = nullptr; });
        if(initialize) CUDA_CHECK(cudaMemset(p,0,std::max<std::size_t>(1,n)*sizeof(HPRLP_FLOAT)));
        rollback.release();
    }
    ~Storage() { cudaFree(p); }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
};
__device__ double clamp_log(double x) { return fmin(bound, fmax(-bound,x)); }
__device__ void require_valid(bool valid) {
    // CUDA failure aborts this configuration; no host factor/norm arithmetic.
    if(!valid) asm("trap;");
}
__device__ double checked_transform(double before,double after) {
    require_valid(!isnan(before) && !isnan(after));
    require_valid(!isfinite(before) || isfinite(after)); return after;
}
__device__ double bounded(double old, double update) {
    require_valid(!isnan(update) && update!=INFINITY);
    return clamp_log(old + ((isfinite(update) && update >= floor_log) ? update : 0.));
}
__device__ double add_log(double old, double x) {
    if (old == -INFINITY) return x;
    double high = fmax(old,x), low = fmin(old,x);
    return high + log1p(exp(low-high));
}

__global__ void count_support(Matrix a, double *degree, double *active) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=a.rows) return;
    double count=0.;
    for (std::int64_t k=a.start(i);k<a.end(i);++k) if(a.value[k]!=0.) ++count;
    degree[i]=count;
    if(count>0.) atomicAdd(active,1.);
}

// Norm outputs are fresh log updates. A and AT read the same total/local logs
// before either update is committed for simultaneous Ruiz and PC stages.
template<bool skip_long=false>
__global__ void group_update(Matrix a, const double *total_self, const double *total_other,
                             const double *self, const double *other, const double *degree,
                             const double *active, bool row_side, int method, double *update) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=a.rows) return;
    if(skip_long && a.end(i)-a.start(i)>=ordered_long_row_threshold)return;
    double maximum=-INFINITY, minimum=INFINITY;
    // Power and scale match _logsum(pow*current) before its multiplier.
    double power = (method==0 || method==1 || method==3) ? 2. :
                   method==6 ? (row_side?.5:1.5) : method==7 ? (row_side?1.5:.5) : 1.;
    for(std::int64_t k=a.start(i);k<a.end(i);++k) {
        if(a.value[k]==0.) continue;
        int j=a.col(k);
        double current=log(fabs(a.value[k]))-total_self[i]-total_other[j]-self[i]-other[j];
        maximum=fmax(maximum,power*current); minimum=fmin(minimum,current);
    }
    double lsum=-INFINITY;
    if(isfinite(maximum)) {
        double sum=0.;
        for(std::int64_t k=a.start(i);k<a.end(i);++k) {
            if(a.value[k]==0.) continue;
            int j=a.col(k);
            double current=log(fabs(a.value[k]))-total_self[i]-total_other[j]-self[i]-other[j];
            sum+=exp(power*current-maximum);
        }
        lsum=maximum+log(sum);
    }
    double ratio=(active[0]>0. && active[1]>0.) ? active[1]/active[0] : 1.;
    double value;
    if(method==0) value=.25*lsum + (row_side?-.125:.125)*log(ratio);
    else if(method==1) value=.25*(lsum-log(fmax(degree[i],1.)));
    else if(method==2) {
        double target=active[0]/fmax(active[1],1.); if(target==0.)target=1.;
        value=lsum-(row_side?0.:log(target));
    }
    else if(method==3) value=lsum; // box uses absolute coordinate roots later
    else if(method==6 || method==7 || method==13) value=.5*lsum;
    else if(method==8 || method==10) value=isfinite(maximum)?.5*minimum+.5*maximum:-INFINITY;
    else if(method==9) value=lsum-log(fmax(degree[i],1.));
    else value=maximum; // full infinity max_rc1 / max_cr1
    update[i]=value;
}
__global__ void commit_update(int n, double *self, const double *update) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) self[i]=bounded(self[i],update[i]);
}
__global__ void accumulate(int n,double *total,const double *stage) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) total[i]+=stage[i];
}

// CR includes explicit stored zeros, with its separate log floor and guard.
__global__ void cr_update(Matrix a,const double *other,double *result) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=a.rows)return;
    double sum=0.; std::int64_t count=a.end(i)-a.start(i);
    for(std::int64_t k=a.start(i);k<a.end(i);++k) sum+=-log(fmax(fabs(a.value[k]),1e-300))-other[a.col(k)];
    result[i]=count?sum/static_cast<double>(count):0.;
}
__global__ void cr_guard(int m,int n,const double *r,const double *d,double *accepted) {
    if(blockIdx.x || threadIdx.x)return;
    double rmin=INFINITY,rmax=-INFINITY,dmin=INFINITY,dmax=-INFINITY;
    bool finite=true;
    for(int i=0;i<m;++i){finite=finite&&isfinite(r[i]);rmin=fmin(rmin,r[i]);rmax=fmax(rmax,r[i]);}
    for(int j=0;j<n;++j){finite=finite&&isfinite(d[j]);dmin=fmin(dmin,d[j]);dmax=fmax(dmax,d[j]);}
    if(m==0)rmin=rmax=0.; if(n==0)dmin=dmax=0.;
    *accepted=finite && rmax-rmin<=bound && dmax-dmin<=bound ? 1.:0.;
}
__global__ void cr_accept(int n,double *total,const double *stage,const double *accepted) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && *accepted)total[i]-=fmin(cr_bound,fmax(-cr_bound,stage[i]));
}

// The box coordinate is a log multiplier, hence the negative total divisor.
// Input logsum excludes this coordinate and includes the opposite coordinate.
__global__ void box_root(int n,const double *logsum,double *coordinate,const double *active,bool row_side) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    if(!isfinite(logsum[i])) {coordinate[i]=0.;return;}
    double ratio=(active[0]>0. && active[1]>0.)?active[1]/active[0]:1.;
    double target= row_side?sqrt(ratio):1./sqrt(ratio);
    double lo=-bound, hi=bound;
    double dl=exp(fmin(logsum[i]+2.*lo,700.))-target+.01*lo;
    double dh=exp(fmin(logsum[i]+2.*hi,700.))-target+.01*hi;
    for(int k=0;k<40;++k) {double mid=(lo+hi)/2.;double derivative=exp(fmin(logsum[i]+2.*mid,700.))-target+.01*mid;if(derivative>0.)hi=mid;else lo=mid;}
    double root=dl>=0.?-bound:dh<=0.?bound:(lo+hi)/2.;
    coordinate[i]=-root;
}

__device__ double row_b(const double *lo,const double *hi,int i) {
    return fmax(isfinite(lo[i])?fabs(lo[i]):0.,isfinite(hi[i])?fabs(hi[i]):0.);
}
constexpr int long_row_threshold=32;
__global__ void collect_long_rows(Matrix a,double *rows,double *count) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<a.rows && a.end(i)-a.start(i)>long_row_threshold)
        rows[static_cast<int>(atomicAdd(count,1.))]=i;
}
struct LongRows {
    Storage rows,count;
    explicit LongRows(Matrix a,bool enabled=true):rows(enabled?a.rows:1,false),count(1) {
        if(enabled)collect_long_rows<<<blocks(a.rows),threads>>>(a,rows.p,count.p);
    }
};
// Virtual symmetric K=[0 A^T c; A 0 b; c^T b^T 0]. No materialization
// is needed; stored duplicates are individual edges and zeros are omitted.
template<bool preserve_order=false,bool skip_long=false>
__global__ void augmented_update(Matrix a,bool row_side,int m,int n,
                                  const double *al,const double *au,const double *c,
                                  const double *tr,const double *td,
                                  const double *aug,int method,double *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.rows)return;
    if(skip_long && a.end(i)-a.start(i)>=ordered_long_row_threshold)return;
    if(!preserve_order && a.end(i)-a.start(i)>long_row_threshold)return;
    int node=row_side?n+i:i;
    double maximum=-INFINITY, lsum=-INFINITY, degree=0.;
    for(std::int64_t k=a.start(i);k<a.end(i);++k) {
        if(a.value[k]==0.)continue;int j=a.col(k),other=row_side?j:n+j;
        double current=log(fabs(a.value[k]))-(row_side?tr[i]+td[j]:td[i]+tr[j])-aug[node]-aug[other];
        maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);++degree;
    }
    double edge=row_side?row_b(al,au,i):fabs(c[i]);
    if(edge!=0.) {double current=log(edge)-(row_side?tr[i]:td[i])-aug[node]-aug[m+n];maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);++degree;}
    out[node]=method==4?.5*maximum:.25*(lsum-log(fmax(degree,1.)));
}
// Short rows keep one thread each; every selected long row gets a full warp.
// Row-list order has no numerical effect: each row uses the same reduction tree.
__global__ void augmented_update_long(Matrix a,bool row_side,int m,int n,
                                      const double *al,const double *au,const double *c,
                                      const double *tr,const double *td,const double *aug,
                                      int method,double *out,const double *rows,const double *count) {
    const int lane=threadIdx.x%32;
    const int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int stride=gridDim.x*blockDim.x/32;
    for(int position=warp;position<static_cast<int>(*count);position+=stride) {
        const int i=static_cast<int>(rows[position]),node=row_side?n+i:i;
        double maximum=-INFINITY,lsum=-INFINITY,degree=0.;
        for(std::int64_t k=a.start(i)+lane;k<a.end(i);k+=32) {
            if(a.value[k]==0.)continue;
            const int j=a.col(k),other=row_side?j:n+j;
            const double current=log(fabs(a.value[k]))-(row_side?tr[i]+td[j]:td[i]+tr[j])-aug[node]-aug[other];
            maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);degree+=1.;
        }
        for(int offset=16;offset;offset/=2) {
            const double next_max=__shfl_down_sync(0xffffffff,maximum,offset);
            const double next_sum=__shfl_down_sync(0xffffffff,lsum,offset);
            const double next_degree=__shfl_down_sync(0xffffffff,degree,offset);
            if(lane<offset){maximum=fmax(maximum,next_max);lsum=add_log(lsum,next_sum);degree+=next_degree;}
        }
        if(lane==0) {
            const double edge=row_side?row_b(al,au,i):fabs(c[i]);
            if(edge!=0.){const double current=log(edge)-(row_side?tr[i]:td[i])-aug[node]-aug[m+n];maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);degree+=1.;}
            out[node]=method==4?.5*maximum:.25*(lsum-log(fmax(degree,1.)));
        }
    }
}
// PC(alpha=1) uses a two-pass log sum without a support normalization.
__global__ void pc_update_short(Matrix a,const double *self,const double *other,double *out) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=a.rows || a.end(i)-a.start(i)>long_row_threshold)return;
    double maximum=-INFINITY,sum=0.;
    for(std::int64_t k=a.start(i);k<a.end(i);++k)
        if(a.value[k]!=0.)maximum=fmax(maximum,log(fabs(a.value[k]))-self[i]-other[a.col(k)]);
    if(isfinite(maximum))
        for(std::int64_t k=a.start(i);k<a.end(i);++k)
            if(a.value[k]!=0.)sum+=exp(log(fabs(a.value[k]))-self[i]-other[a.col(k)]-maximum);
    out[i]=isfinite(maximum)?.5*(maximum+log(sum)):-INFINITY;
}
__global__ void pc_update_long(Matrix a,const double *self,const double *other,double *out,
                              const double *rows,const double *count) {
    const int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int stride=gridDim.x*blockDim.x/32;
    for(int position=warp;position<static_cast<int>(*count);position+=stride) {
        const int i=static_cast<int>(rows[position]);
        double maximum=-INFINITY,sum=0.;
        for(std::int64_t k=a.start(i)+lane;k<a.end(i);k+=32)
            if(a.value[k]!=0.)maximum=fmax(maximum,log(fabs(a.value[k]))-self[i]-other[a.col(k)]);
        for(int offset=16;offset;offset/=2){double next=__shfl_down_sync(0xffffffff,maximum,offset);if(lane<offset)maximum=fmax(maximum,next);}
        maximum=__shfl_sync(0xffffffff,maximum,0);
        if(isfinite(maximum))
            for(std::int64_t k=a.start(i)+lane;k<a.end(i);k+=32)
                if(a.value[k]!=0.)sum+=exp(log(fabs(a.value[k]))-self[i]-other[a.col(k)]-maximum);
        for(int offset=16;offset;offset/=2){double next=__shfl_down_sync(0xffffffff,sum,offset);if(lane<offset)sum+=next;}
        if(lane==0)out[i]=isfinite(maximum)?.5*(maximum+log(sum)):-INFINITY;
    }
}
__global__ void augmented_scalar(int m,int n,const double *al,const double *au,const double *c,
                                  const double *tr,const double *td,const double *aug,int method,double *out) {
    if(blockIdx.x||threadIdx.x)return;
    double maximum=-INFINITY,lsum=-INFINITY,degree=0.;
    // CPU constructs b-edges followed by c-edges in the scalar row.
    for(int i=0;i<m;++i){double edge=row_b(al,au,i);if(edge!=0.){double current=log(edge)-tr[i]-aug[n+i]-aug[m+n];maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);++degree;}}
    for(int j=0;j<n;++j){double edge=fabs(c[j]);if(edge!=0.){double current=log(edge)-td[j]-aug[j]-aug[m+n];maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);++degree;}}
    out[m+n]=method==4?.5*maximum:.25*(lsum-log(fmax(degree,1.)));
}

// Evaluate independent scalar-row terms in parallel, then retain the original
// b-before-c serial accumulation. The row/column update buffers are unused by
// the augmented stage and provide this scratch without another allocation.
__global__ void ordered_scalar_terms(int m,int n,const double *al,const double *au,const double *c,
                                     const double *tr,const double *td,const double *aug,
                                     double *row_terms,double *col_terms) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<m) {
        const double edge=row_b(al,au,k);
        if(edge!=0.)row_terms[k]=log(edge)-tr[k]-aug[n+k]-aug[m+n];
    }
    if(k<n) {
        const double edge=fabs(c[k]);
        if(edge!=0.)col_terms[k]=log(edge)-td[k]-aug[k]-aug[m+n];
    }
}
__global__ void ordered_scalar_finish(int m,int n,const double *al,const double *au,const double *c,
                                      const double *row_terms,const double *col_terms,int method,double *out) {
    if(blockIdx.x||threadIdx.x)return;
    double maximum=-INFINITY,lsum=-INFINITY,degree=0.;
    for(int i=0;i<m;++i)if(row_b(al,au,i)!=0.) {
        const double current=row_terms[i];maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);++degree;
    }
    for(int j=0;j<n;++j)if(fabs(c[j])!=0.) {
        const double current=col_terms[j];maximum=fmax(maximum,current);lsum=add_log(lsum,2.*current);++degree;
    }
    out[m+n]=method==4?.5*maximum:.25*(lsum-log(fmax(degree,1.)));
}

struct ScalarReduction { double maximum, log_sum, degree; };
__device__ ScalarReduction combine_scalar(ScalarReduction a, ScalarReduction b) {
    return {fmax(a.maximum,b.maximum),add_log(a.log_sum,b.log_sum),a.degree+b.degree};
}
__device__ ScalarReduction reduce_scalar_block(ScalarReduction value) {
    __shared__ ScalarReduction values[threads];
    const int lane=threadIdx.x;
    values[lane]=value;
    __syncthreads();
    for(int offset=threads/2;offset;offset/=2) {
        if(lane<offset) values[lane]=combine_scalar(values[lane],values[lane+offset]);
        __syncthreads();
    }
    return values[0];
}
// Fixed reduction trees avoid atomics and scheduling-dependent sums. The
// virtual scalar row retains b-edges followed by c-edges, including exactly
// the same nonzero support; only floating-point summation order changes.
__global__ void augmented_scalar_partials(int m,int n,const double *al,const double *au,const double *c,
                                         const double *tr,const double *td,const double *aug,
                                         ScalarReduction *partials) {
    ScalarReduction value{-INFINITY,-INFINITY,0.};
    const std::int64_t size=static_cast<std::int64_t>(m)+n;
    const std::int64_t stride=static_cast<std::int64_t>(gridDim.x)*blockDim.x;
    for(std::int64_t k=static_cast<std::int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;k<size;k+=stride) {
        const bool row_side=k<m;
        const int i=static_cast<int>(row_side?k:k-m);
        const double edge=row_side?row_b(al,au,i):fabs(c[i]);
        if(edge==0.) continue;
        const double current=log(edge)-(row_side?tr[i]:td[i])-aug[row_side?n+i:i]-aug[m+n];
        value.maximum=fmax(value.maximum,current);
        value.log_sum=add_log(value.log_sum,2.*current);
        value.degree+=1.;
    }
    value=reduce_scalar_block(value);
    if(threadIdx.x==0) partials[blockIdx.x]=value;
}
__global__ void augmented_scalar_finish(int count,const ScalarReduction *partials,int scalar_node,
                                       int method,double *out) {
    ScalarReduction value{-INFINITY,-INFINITY,0.};
    for(int k=threadIdx.x;k<count;k+=blockDim.x) value=combine_scalar(value,partials[k]);
    value=reduce_scalar_block(value);
    if(threadIdx.x==0)
        out[scalar_node]=method==4?.5*value.maximum:.25*(value.log_sum-log(fmax(value.degree,1.)));
}

// Ordered scalar and matrix rows only read the current augmented factors and
// write disjoint outputs. Join before commit; signal each next round after it.
struct OrderedScalarStream {
    cudaStream_t stream=nullptr;
    cudaEvent_t ready=nullptr,done=nullptr;
    explicit OrderedScalarStream(bool enabled) {
        if(!enabled)return;
        auto rollback=hprlp::make_scope_exit([&]{release();});
        // Concurrency is optional. If its handles cannot be allocated, retain
        // the original serial launch path; other CUDA errors still propagate.
        if(!created(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return;
        if(!created(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming)))return;
        if(!created(cudaEventCreateWithFlags(&done,cudaEventDisableTiming)))return;
        rollback.release();
    }
    static bool created(cudaError_t status) {
        if(status==cudaErrorMemoryAllocation) {
            // Clear only the recoverable allocation error, never an unrelated
            // pending launch error from the caller's earlier work.
            if(cudaPeekAtLastError()==status)(void)cudaGetLastError();
            return false;
        }
        CUDA_CHECK(status);return true;
    }
    void release() noexcept {
        if(stream)cudaStreamSynchronize(stream);
        if(done)cudaEventDestroy(done);
        if(ready)cudaEventDestroy(ready);
        if(stream)cudaStreamDestroy(stream);
        stream=nullptr;ready=done=nullptr;
    }
    ~OrderedScalarStream(){release();}
    OrderedScalarStream(const OrderedScalarStream&)=delete;
    OrderedScalarStream&operator=(const OrderedScalarStream&)=delete;
    void begin() {
        CUDA_CHECK(cudaEventRecord(ready,0));
        CUDA_CHECK(cudaStreamWaitEvent(stream,ready,0));
    }
    void join() {
        CUDA_CHECK(cudaEventRecord(done,stream));
        CUDA_CHECK(cudaStreamWaitEvent(0,done,0));
    }
};

#include "ordered_rms_replay.cuh"

inline void compute_factors(Matrix a,Matrix at,int m,int n,
                             const double *al,const double *au,const double *c,
                             const Descriptor &config,double *total_r,double *total_d,bool preserve_order=false) {
    (void)hprlp::rms::checked_virtual_size(m, n);
    const bool needs_support=config.family==0 || config.family==1 || config.family==2 ||
                             config.family==3 || config.family==9;
    Storage rd(needs_support?m:1),cd(needs_support?n:1),active(2),r(m),d(n),ur(m),ud(n),accepted(1);
    if(needs_support) {
        count_support<<<blocks(m),threads>>>(a,rd.p,active.p);
        count_support<<<blocks(n),threads>>>(at,cd.p,active.p+1);
    }
    if(config.cr) {
        for(int k=0;k<20;++k){cr_update<<<blocks(m),threads>>>(a,d.p,r.p);cr_update<<<blocks(n),threads>>>(at,r.p,d.p);}
        cr_guard<<<1,1>>>(m,n,r.p,d.p,accepted.p);
        cr_accept<<<blocks(m),threads>>>(m,total_r,r.p,accepted.p);
        cr_accept<<<blocks(n),threads>>>(n,total_d,d.p,accepted.p);
        CUDA_CHECK(cudaMemset(r.p,0,std::max(1,m)*sizeof(double)));
        CUDA_CHECK(cudaMemset(d.p,0,std::max(1,n)*sizeof(double)));
    }
    auto update=[&](bool row_side,int method) {
        group_update<<<blocks(row_side?m:n),threads>>>(row_side?a:at,row_side?total_r:total_d,row_side?total_d:total_r,
            row_side?r.p:d.p,row_side?d.p:r.p,row_side?rd.p:cd.p,active.p,row_side,method,row_side?ur.p:ud.p);
    };
    // Box must pass a full zero own-coordinate vector, not a scalar.
    Storage zero(config.family==3?std::max(m,n):1);
    auto box_update=[&](bool row_side) {
        group_update<<<blocks(row_side?m:n),threads>>>(row_side?a:at,row_side?total_r:total_d,row_side?total_d:total_r,
             zero.p,row_side?d.p:r.p,row_side?rd.p:cd.p,active.p,row_side,3,row_side?ur.p:ud.p);
        box_root<<<blocks(row_side?m:n),threads>>>(row_side?m:n,row_side?ur.p:ud.p,row_side?r.p:d.p,active.p,row_side);
    };
    int family=config.family;
    const bool cooperative=(family==4||family==5) && !preserve_order;
    LongRows long_r(a,cooperative),long_d(at,cooperative);
    std::optional<ordered_replay::Plan> replay;
    if(family==4||family==5) {
        Storage aug(static_cast<std::size_t>(m)+n+1),out(static_cast<std::size_t>(m)+n+1);
        const int scalar_blocks=std::min(4096,blocks(m+n));
        Storage scalar_scratch(preserve_order?1:3*scalar_blocks);
        auto *partials=reinterpret_cast<ScalarReduction*>(scalar_scratch.p);
        static_assert(sizeof(ScalarReduction)==3*sizeof(double),"Scalar reduction scratch layout");
        replay.emplace(a,at,m,n,preserve_order&&family==5);
        OrderedScalarStream scalar_stream(preserve_order&&!replay->enabled);
        for(int k=0;k<10;++k){
            if(replay->enabled) {
                augmented_update<true,true><<<blocks(m),threads>>>(a,true,m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
                augmented_update<true,true><<<blocks(n),threads>>>(at,false,m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
                replay->augmented(a,at,m,n,al,au,c,total_r,total_d,aug.p,out.p);
            } else if(preserve_order) {
                if(scalar_stream.stream) {
                    scalar_stream.begin();
                    ordered_scalar_terms<<<blocks(std::max(m,n)),threads,0,scalar_stream.stream>>>(m,n,al,au,c,total_r,total_d,aug.p,ur.p,ud.p);
                    ordered_scalar_finish<<<1,1,0,scalar_stream.stream>>>(m,n,al,au,c,ur.p,ud.p,family,out.p);
                }
                augmented_update<true><<<blocks(m),threads>>>(a,true,m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
                augmented_update<true><<<blocks(n),threads>>>(at,false,m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
                if(scalar_stream.stream)scalar_stream.join();
                else augmented_scalar<<<1,1>>>(m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
            } else {
                augmented_update<<<blocks(m),threads>>>(a,true,m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
                augmented_update<<<blocks(n),threads>>>(at,false,m,n,al,au,c,total_r,total_d,aug.p,family,out.p);
                augmented_update_long<<<std::min(4096,blocks(m)),threads>>>(a,true,m,n,al,au,c,total_r,total_d,aug.p,family,out.p,long_r.rows.p,long_r.count.p);
                augmented_update_long<<<std::min(4096,blocks(n)),threads>>>(at,false,m,n,al,au,c,total_r,total_d,aug.p,family,out.p,long_d.rows.p,long_d.count.p);
                augmented_scalar_partials<<<scalar_blocks,threads>>>(m,n,al,au,c,total_r,total_d,aug.p,partials);
                augmented_scalar_finish<<<1,threads>>>(scalar_blocks,partials,m+n,family,out.p);
            }
            commit_update<<<blocks(m+n+1),threads>>>(m+n+1,aug.p,out.p);
        }
        accumulate<<<blocks(m),threads>>>(m,total_r,aug.p+n);
        accumulate<<<blocks(n),threads>>>(n,total_d,aug.p);
    } else {
        int iterations=(family==2||family==3)?20:((family==0||family==1||family==8||family==9||family==10)?10:1);
        for(int k=0;k<iterations;++k) {
            if(family==3){box_update(true);box_update(false);}
            else if(family==2||family>=8) {
                bool first=family!=12;
                update(first,family);commit_update<<<blocks(first?m:n),threads>>>(first?m:n,first?r.p:d.p,first?ur.p:ud.p);
                update(!first,family);commit_update<<<blocks(first?n:m),threads>>>(first?n:m,first?d.p:r.p,first?ud.p:ur.p);
            } else {
                update(true,family);update(false,family);
                commit_update<<<blocks(m),threads>>>(m,r.p,ur.p);commit_update<<<blocks(n),threads>>>(n,d.p,ud.p);
            }
        }
        accumulate<<<blocks(m),threads>>>(m,total_r,r.p);
        accumulate<<<blocks(n),threads>>>(n,total_d,d.p);
    }
    if(config.pc) {
        CUDA_CHECK(cudaMemset(r.p,0,std::max(1,m)*sizeof(double)));CUDA_CHECK(cudaMemset(d.p,0,std::max(1,n)*sizeof(double)));
        if(cooperative) {
            pc_update_short<<<blocks(m),threads>>>(a,total_r,total_d,ur.p);
            pc_update_short<<<blocks(n),threads>>>(at,total_d,total_r,ud.p);
            pc_update_long<<<std::min(4096,blocks(m)),threads>>>(a,total_r,total_d,ur.p,long_r.rows.p,long_r.count.p);
            pc_update_long<<<std::min(4096,blocks(n)),threads>>>(at,total_d,total_r,ud.p,long_d.rows.p,long_d.count.p);
        } else if(replay&&replay->enabled) {
            group_update<true><<<blocks(m),threads>>>(a,total_r,total_d,r.p,d.p,rd.p,active.p,true,13,ur.p);
            group_update<true><<<blocks(n),threads>>>(at,total_d,total_r,d.p,r.p,cd.p,active.p,false,13,ud.p);
            replay->pc(a,at,m,n,al,au,c,total_r,total_d,r.p,d.p,ur.p,ud.p);
        } else {update(true,13);update(false,13);}
        commit_update<<<blocks(m),threads>>>(m,r.p,ur.p);commit_update<<<blocks(n),threads>>>(n,d.p,ud.p);
        accumulate<<<blocks(m),threads>>>(m,total_r,r.p);accumulate<<<blocks(n),threads>>>(n,total_d,d.p);
    }
    CUDA_CHECK(cudaGetLastError());
}
__global__ void exponentiate(int n,double *logs,bool pow2) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    require_valid(isfinite(logs[i]));
    double exponent=nearbyint(logs[i]/log_two);
    if(pow2)require_valid(exponent>=-1074. && exponent<=1023.);
    double factor=pow2?ldexp(1.,static_cast<int>(exponent)):exp(logs[i]);
    require_valid(isfinite(factor) && factor>0.);logs[i]=factor;
}
__global__ void apply_matrix(Matrix a,const double *r,const double *d,bool transpose) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=a.rows)return;
    for(std::int64_t k=a.start(i);k<a.end(i);++k) {
        int j=a.col(k);double before=a.value[k];require_valid(isfinite(before));
        double intermediate=checked_transform(before,before/r[transpose?j:i]);
        a.value[k]=checked_transform(intermediate,intermediate/d[transpose?i:j]);
    }
}
// Each entry still performs the same two checked divisions in the same order.
// A warp shares a row so a long column in AT does not serialize application.
__global__ void apply_matrix_parallel(Matrix a,const double *r,const double *d,bool transpose) {
    const int lane=threadIdx.x%32,warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int stride=gridDim.x*blockDim.x/32;
    for(int i=warp;i<a.rows;i+=stride)for(std::int64_t k=a.start(i)+lane;k<a.end(i);k+=32) {
        int j=a.col(k);double before=a.value[k];require_valid(isfinite(before));
        double intermediate=checked_transform(before,before/r[transpose?j:i]);
        a.value[k]=checked_transform(intermediate,intermediate/d[transpose?i:j]);
    }
}
__global__ void apply_rows(int m,double *al,double *au,double *norm,const double *r) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<m){al[i]=checked_transform(al[i],al[i]/r[i]);au[i]=checked_transform(au[i],au[i]/r[i]);norm[i]*=r[i];}
}
__global__ void apply_cols(int n,double *c,double *l,double *u,double *norm,const double *d) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){require_valid(isfinite(c[i]));c[i]=checked_transform(c[i],c[i]/d[i]);l[i]=checked_transform(l[i],l[i]*d[i]);u[i]=checked_transform(u[i],u[i]*d[i]);norm[i]*=d[i];}
}

inline const Descriptor *selected() {
    return &descriptors[0]; // Fixed extended RMS10 + PC1; no environment selector.
}
// The sole permitted factor download is compiled explicitly for test builds.
#ifdef HPRLP_GPU_SCALING_TEST_CAPTURE
inline void capture(const Descriptor &config,int m,int n,const double *r,const double *d);
#endif
inline void apply_extended_rms_pc_scaling(LP_info_gpu *lp,double *row_norm,double *col_norm,const HPRLP_parameters *param,bool preserve_order=false) {
    (void)hprlp::rms::checked_virtual_size(lp->m, lp->n);
    const Descriptor *config=selected();if(!config)return;
    if(param->use_CR_scaling||param->use_Ruiz_scaling||param->use_Pock_Chambolle_scaling||!param->use_bc_scaling)
        throw std::runtime_error("External CUDA scaling requires native CR/Ruiz/PC=false and bc=true");
    std::cout<<"GPU_SCALING_BACKEND=CUDA\nGPU_SCALING_CONFIG_ID="<<config->id
             <<"\nGPU_SCALING_DESCRIPTOR_SHA256="<<config->sha<<"\n";
    std::cout<<"GPU_SCALING_REDUCTION_ORDER="<<(preserve_order?"original":"parallel")<<"\n";
    Storage r(lp->m),d(lp->n);
    compute_factors(view(lp->A),view(lp->AT),lp->m,lp->n,lp->AL,lp->AU,lp->c,*config,r.p,d.p,preserve_order);
    exponentiate<<<blocks(lp->m),threads>>>(lp->m,r.p,config->family==10);
    exponentiate<<<blocks(lp->n),threads>>>(lp->n,d.p,config->family==10);
#ifdef HPRLP_GPU_SCALING_TEST_CAPTURE
    capture(*config,lp->m,lp->n,r.p,d.p);
#endif
    if(preserve_order) {
        apply_matrix_parallel<<<std::min(4096,blocks(lp->m)),threads>>>(view(lp->A),r.p,d.p,false);
        apply_matrix_parallel<<<std::min(4096,blocks(lp->n)),threads>>>(view(lp->AT),r.p,d.p,true);
    } else {
        apply_matrix<<<blocks(lp->m),threads>>>(view(lp->A),r.p,d.p,false);
        apply_matrix<<<blocks(lp->n),threads>>>(view(lp->AT),r.p,d.p,true);
    }
    apply_rows<<<blocks(lp->m),threads>>>(lp->m,lp->AL,lp->AU,row_norm,r.p);
    apply_cols<<<blocks(lp->n),threads>>>(lp->n,lp->c,lp->l,lp->u,col_norm,d.p);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
} // namespace structure_rms

#ifdef HPRLP_GPU_SCALING_TEST_CAPTURE
#include <fstream>
#include <iomanip>
#include <vector>
namespace structure_rms {
inline void capture(const Descriptor &config,int m,int n,const double *r,const double *d) {
    const char *path=std::getenv("HPRLP_GPU_SCALING_CAPTURE");if(!path)return;
    std::vector<double> rows(m),cols(n);
    CUDA_CHECK(cudaMemcpy(rows.data(),r,m*sizeof(double),cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(cols.data(),d,n*sizeof(double),cudaMemcpyDeviceToHost));
    std::ofstream stream(path);if(!stream)throw std::runtime_error("Cannot write test factor capture");
    stream<<std::setprecision(17)<<"{\"method_config_id\":\""<<config.id<<"\",\"row_divisors\":[";
    for(int i=0;i<m;++i){if(i)stream<<',';stream<<rows[i];}
    stream<<"],\"col_divisors\":[";
    for(int j=0;j<n;++j){if(j)stream<<',';stream<<cols[j];}stream<<"]}\n";
}
}
#endif
