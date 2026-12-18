#include "../../common/lp_clock.h"
#include "../state/solver.hpp"
#include "row_sparsify_device.h"
#include "../kernels/row_sparsify_kernels.cuh"
#include "../state/preprocessing/preprocess.h"
#include "../../gpu/memory/compressible_memory.h"
#include "../state/spmvop.h"
#include "../../common/scope_exit.h"
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace hprlp { namespace row_sparsify {
namespace {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
void checked(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Array {
    T* p=nullptr;
    Array()=default;explicit Array(std::size_t n) {allocate(n);}
    Array(const Array&)=delete;Array& operator=(const Array&)=delete;
    ~Array() {if(p) cudaFree(p);}
    void allocate(std::size_t n) {
        if(n>SIZE_MAX/sizeof(T)) throw std::bad_alloc();
        if(p) checked(cudaFree(p));p=nullptr;
        if(n) checked(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
    }
    T* release() {T* q=p;p=nullptr;return q;}
    void get(T* q,std::size_t n) const {checked(cudaMemcpy(q,p,n*sizeof(T),cudaMemcpyDeviceToHost));}
};
struct ModelOwner {
    LP_info_gpu model{};
    ~ModelOwner() {free_lp_info_on_error(&model);}
    LP_info_gpu release() {auto out=model;model=LP_info_gpu{};return out;}
};
template<class T> void allocate_model(T** p,std::size_t n) {
    if(n>SIZE_MAX/sizeof(T)) throw std::bad_alloc();
    checked(hprlp_device_malloc_compressible(p,n*sizeof(T)));
}
template<class T> void upload(T** p,const T* h,std::size_t n) {
    allocate_model(p,n);checked(cudaMemcpy(*p,h,n*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> void duplicate(T** p,const T* d,std::size_t n) {
    allocate_model(p,n);checked(cudaMemcpy(*p,d,n*sizeof(T),cudaMemcpyDeviceToDevice));
}
constexpr int nt=256;
int grid(std::int64_t n) {return int(std::min<std::int64_t>(8192,(n+nt-1)/nt));}
template<class To,class From> __global__ void convert(const From* a,To* b,std::int64_t n) {
    for(auto k=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<n;k+=std::int64_t(blockDim.x)*gridDim.x) b[k]=To(a[k]);
}
template<class To,class From> __global__ void certify_offsets(
        const From* source,To* destination,int rows,std::int64_t nnz,int* invalid) {
    for(auto i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<=rows;i+=std::int64_t(blockDim.x)*gridDim.x) {
        auto a=std::int64_t(source[i]);
        bool bad=a<0 || a>nnz || (i==0 && a!=0) || (i==rows && a!=nnz)
            || (i>0 && a<std::int64_t(source[i-1])) || (sizeof(To)==4 && a>INT32_MAX);
        if(bad) atomicExch(invalid,1);
        destination[i]=To(a);
    }
}
enum Gate {Go=0,InvalidOffsets,NoRows,ScreenBudget,InvalidColumn,NoPairs,PairBudget,NoCancellation,LowGain};
struct Counters {int invalid=0,candidates=0,changed=0,max_depth=0,gate=0,valid=0;unsigned long long work=0,saved=0;std::int64_t total=0;};
__global__ void screen_gate(const int* count,int max_candidates,Counters* s) {
    s->gate=s->invalid?InvalidOffsets:*count==0?NoRows:*count>max_candidates?ScreenBudget:Go;
}
__global__ void pair_gate(std::int64_t nnz,std::int64_t limit,Counters* s) {
    auto budget=limit?limit:(nnz>INT64_MAX/4?INT64_MAX:nnz*4);
    s->gate=s->invalid?InvalidColumn:s->candidates==0?NoPairs:s->work>static_cast<unsigned long long>(budget)?PairBudget:Go;
}
__global__ void gain_gate(std::int64_t nnz,double minimum,Counters* s) {
    s->total=nnz-std::int64_t(s->saved);
    s->gate=s->changed==0?NoCancellation:static_cast<double>(s->saved)/nnz<minimum?LowGain:Go;
}
const char* gate_reason(int code) {
    switch(code) {case InvalidOffsets:return "invalid_offsets";case NoRows:return "no_eligible_rows";
    case ScreenBudget:return "screen_budget";case InvalidColumn:return "invalid_column";case NoPairs:return "no_candidates";
    case PairBudget:return "pair_budget";case NoCancellation:return "no_cancellations";case LowGain:return "low_gain";default:return "ready";}
}
__global__ void filter_rows(int m,std::int64_t nnz,const std::int64_t* ptr,
                            const int* ptr32,const double* al,const double* au,int* flags,Counters* stats) {
    for(auto row=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<m;row+=std::int64_t(blockDim.x)*gridDim.x) {
        std::int64_t a=ptr?ptr[row]:ptr32[row],b=ptr?ptr[row+1]:ptr32[row+1];
        bool valid=a>=0 && b>=a && b<=nnz;
        if(!valid || (row==0 && a!=0) || (row==m-1 && b!=nnz)) atomicExch(&stats->invalid,1);
        flags[row]=valid && b-a>=16 && isfinite(al[row]) && al[row]==au[row];
    }
}
__global__ void make_keys(int count,int n,const int* rows,const std::int64_t* ptr,
                          const int* ids,unsigned long long* keys,Counters* stats) {
    for(auto k=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<count;k+=std::int64_t(blockDim.x)*gridDim.x) {
        int row=rows[k],col=ids[ptr[row]];
        if(col<0 || col>=n) atomicExch(&stats->invalid,1);
        keys[k]=(static_cast<unsigned long long>(static_cast<unsigned>(col))<<32)|static_cast<unsigned>(row);
    }
}
__global__ void make_pairs(int count,const unsigned long long* keys,const std::int64_t* ptr,
                           const double* values,const double* rhs,Candidate* pairs,Counters* stats) {
    for(auto k=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<count;k+=std::int64_t(blockDim.x)*gridDim.x) {
        int row=int(unsigned(keys[k])),parent=row;
        if(k>0 && (keys[k]>>32)==(keys[k-1]>>32)) {
            int previous=int(unsigned(keys[k-1]));
            double x=values[ptr[row]],y=values[ptr[previous]];
            int alpha=x==y?1:x==-y?-1:0;
            // Cheap exact rejection before the full cooperative merge.
            if(alpha && (rhs[row]==alpha*rhs[previous] || rhs[row]==0 || rhs[previous]==0)) {
                parent=previous;atomicAdd(&stats->candidates,1);
                atomicAdd(&stats->work,static_cast<unsigned long long>(ptr[row+1]-ptr[row]+ptr[parent+1]-ptr[parent]));
            }
        }
        pairs[k]={row,parent,rhs[row],rhs[parent]};
    }
}
__global__ void any_valid_decision(int count,const Decision* decisions,Counters* stats) {
    using Reduce=cub::BlockReduce<int,nt>;
    __shared__ typename Reduce::TempStorage scratch;
    int valid=0;
    for(auto k=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<count;k+=std::int64_t(blockDim.x)*gridDim.x)
        valid|=decisions[k].valid;
    int total=Reduce(scratch).Sum(valid);
    if(threadIdx.x==0 && total) atomicExch(&stats->valid,1);
}
__global__ void accepted_gate(Counters* stats) {stats->gate=stats->valid?Go:NoCancellation;}
__global__ void init_lengths(int m,const std::int64_t* ptr,std::int64_t* lengths) {
    for(auto i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<=m;i+=std::int64_t(blockDim.x)*gridDim.x)
        lengths[i]=i<m?ptr[i+1]-ptr[i]:0;
}
// One thread per independent first-column group, walking at most the bounded
// eligible count. Ordered choices match the CPU reference without host scans.
__global__ void select_chains(int count,const unsigned long long* keys,const Candidate* pairs,
                              const Decision* decisions,const std::int64_t* ptr,int cap,
                              int* parents,int* alpha,std::int64_t* lengths,Counters* stats) {
    for(auto begin=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;begin<count;begin+=std::int64_t(blockDim.x)*gridDim.x) {
        if(begin>0 && (keys[begin]>>32)==(keys[begin-1]>>32)) continue;
        int depth=0;
        for(auto k=begin;k<count && (keys[k]>>32)==(keys[begin]>>32);++k) {
            auto pair=pairs[k];auto d=decisions[k];
            if(pair.parent<pair.row && d.valid && depth<cap) {
                parents[pair.row]=pair.parent;alpha[pair.row]=d.alpha;lengths[pair.row]=d.nnz;++depth;
                atomicAdd(&stats->changed,1);atomicMax(&stats->max_depth,depth);
                atomicAdd(&stats->saved,static_cast<unsigned long long>(ptr[pair.row+1]-ptr[pair.row]-d.nnz));
            } else depth=0;
        }
    }
}
__global__ void replace_rhs(int count,const Candidate* pairs,const Decision* decisions,
                            const int* parents,double* al,double* au) {
    for(auto k=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<count;k+=std::int64_t(blockDim.x)*gridDim.x) {
        auto p=pairs[k];if(parents[p.row]==p.parent) al[p.row]=au[p.row]=decisions[k].rhs;
    }
}
__global__ void unscale_candidate(int m,int n,const double* xb,const double* yb,const double* zb,
                                   const double* row_norm,const double* col_norm,double b,double c,
                                   double* x,double* y,double* z) {
    for(auto j=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;j<n;j+=std::int64_t(blockDim.x)*gridDim.x) {
        x[j]=b*(xb[j]/col_norm[j]);z[j]=c*(zb[j]*col_norm[j]);
    }
    for(auto i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<m;i+=std::int64_t(blockDim.x)*gridDim.x)
        y[i]=c*(yb[i]/row_norm[i]);
}
__global__ void recover_rows(int m,const int* parents,const int* alpha,const double* input,double* output) {
    for(auto row=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;row<m;row+=std::int64_t(blockDim.x)*gridDim.x) {
        int p=parents[row];
        if(p>=0) output[p]=input[p]-alpha[row]*input[row]; // Unique parent by sorted adjacency.
    }
}
struct Raw {
    double row2=0,bound2=0,rhs2=0,cost2=0,dual2=0,primal=0,dual=0,comp=0,cone=0;
    double row_max=0,row_scale=0,dual_max=0,dual_scale=0;
    int outside=0;
    int bad=0;
};
struct AddRaw {
    __host__ __device__ Raw operator()(const Raw& a,const Raw& b) const {
        Raw c;c.row2=a.row2+b.row2;c.bound2=a.bound2+b.bound2;c.rhs2=a.rhs2+b.rhs2;
        c.row_max=fmax(a.row_max,b.row_max);c.row_scale=fmax(a.row_scale,b.row_scale);
        c.dual_max=fmax(a.dual_max,b.dual_max);c.dual_scale=fmax(a.dual_scale,b.dual_scale);
        c.outside=a.outside|b.outside;
        c.cost2=a.cost2+b.cost2;c.dual2=a.dual2+b.dual2;c.primal=a.primal+b.primal;
        c.dual=a.dual+b.dual;c.comp=a.comp+b.comp;c.cone=a.cone>b.cone?a.cone:b.cone;c.bad=a.bad|b.bad;return c;
    }
};
__device__ double bound_error(double x,double l,double u) {
    return fmax(0.,fmax(isfinite(l)?l-x:0.,isfinite(u)?x-u:0.));
}
__device__ double cone_error(double y,double l,double u) {
    return fmax(0.,fmax(!isfinite(l)?y:0.,!isfinite(u)?-y:0.));
}
__global__ void kkt_rows(int m,const int* ptr32,const std::int64_t* ptr64,
                         const int* ids,const double* values,const double* al,const double* au,
                         const double* x,const double* y,double* aty,Raw* partials) {
    using Sum=cub::BlockReduce<double,nt>;
    __shared__ typename Sum::TempStorage scratch;
    Raw out;
    for(auto row=std::int64_t(blockIdx.x);row<m;row+=gridDim.x) {
        auto begin=ptr64?ptr64[row]:ptr32[row],end=ptr64?ptr64[row+1]:ptr32[row+1];
        double ax=0;
        for(auto k=begin+threadIdx.x;k<end;k+=blockDim.x) {
            double a=values[k];int j=ids[k];ax+=a*x[j];atomicAdd(aty+j,a*y[row]);
        }
        double activity=Sum(scratch).Sum(ax);__syncthreads();
        if(threadIdx.x==0) {
            double l=al[row],u=au[row],v=bound_error(activity,l,u);
            out.row2+=v*v;
            double b=fmax(isfinite(l)?fabs(l):0.,isfinite(u)?fabs(u):0.);out.rhs2+=b*b;
            out.row_max=fmax(out.row_max,v);
            out.row_scale=fmax(out.row_scale,fmax(b,fabs(activity)));
            out.outside|=!(l<=u && l<INFINITY && u>-INFINITY);
            out.cone=fmax(out.cone,cone_error(y[row],l,u));
            double support=y[row]>=0?l:u;
            if(isfinite(support)) {out.dual+=y[row]*support;out.comp+=fabs(y[row]*(activity-support));}
            if(!isfinite(activity) || !isfinite(y[row])) out.bad=1;
        }
        __syncthreads();
    }
    if(threadIdx.x==0) partials[blockIdx.x]=out;
}
__global__ void kkt_columns(int n,const double* c,const double* l,const double* u,
                            const double* x,const double* z,const double* aty,Raw* partials) {
    using Reduce=cub::BlockReduce<Raw,nt>;
    __shared__ typename Reduce::TempStorage scratch;
    Raw out;
    for(auto j=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;j<n;j+=std::int64_t(blockDim.x)*gridDim.x) {
        double v=bound_error(x[j],l[j],u[j]);out.bound2+=v*v;out.cost2+=c[j]*c[j];
        double r=c[j]-aty[j]-z[j];out.dual2+=r*r;out.primal+=c[j]*x[j];
        out.dual_max=fmax(out.dual_max,fabs(r));
        out.dual_scale=fmax(out.dual_scale,fmax(fabs(c[j]),fabs(aty[j])));
        out.outside|=!(l[j]<=x[j] && x[j]<=u[j]);
        out.cone=fmax(out.cone,cone_error(z[j],l[j],u[j]));
        double support=z[j]>=0?l[j]:u[j];
        if(isfinite(support)) {out.dual+=z[j]*support;out.comp+=fabs(z[j]*(x[j]-support));}
        if(!isfinite(x[j]) || !isfinite(z[j]) || !isfinite(r)) out.bad=1;
    }
    Raw total=Reduce(scratch).Reduce(out,AddRaw{});
    if(threadIdx.x==0) partials[blockIdx.x]=total;
}
struct GpuValidation {double primal,dual,gap,rp,rd,cone,comp;int valid;HPRLP_lifted lifted;};
__global__ void finish_validation(const Raw* raw,double constant,GpuValidation* out) {
    auto r=*raw;double scale=1+fabs(r.primal)+fabs(r.dual);GpuValidation v;
    v.primal=r.primal+constant;v.dual=r.dual+constant;v.gap=fabs(r.primal-r.dual)/scale;
    v.rp=fmax(sqrt(r.row2),sqrt(r.bound2))/(1+sqrt(r.rhs2));v.rd=sqrt(r.dual2)/(1+sqrt(r.cost2));
    v.cone=r.cone;v.comp=r.comp/scale;
    // A finite quotient is not sufficient: an overflowed norm/scale can turn
    // a nonzero residual into zero. Fail closed before certifying the result.
    v.valid=!r.bad && isfinite(r.row2) && isfinite(r.bound2) && isfinite(r.rhs2) &&
        isfinite(r.cost2) && isfinite(r.dual2) && isfinite(scale) &&
        isfinite(v.primal) && isfinite(v.dual) && isfinite(v.gap) &&
        isfinite(v.rp) && isfinite(v.rd);
    // LP is the Q=0, interval-only case. Do not include the common offset
    // in the gap scale, project the prices, or relax the box domain.
    v.lifted={r.row_max/(1.+r.row_scale),r.dual_max/(1.+r.dual_scale),
              fabs(r.primal-r.dual)/(1.+fmax(fabs(r.primal),fabs(r.dual))),
              v.valid && !r.outside && r.cone==0.,
              r.row_max,r.dual_max,v.primal,v.dual};
    *out=v;
}
}
struct DeviceState {
    LP_info_gpu original{};
    int* parents=nullptr;int* alpha=nullptr;
    ~DeviceState() {free_lp_info_on_error(&original);if(parents) cudaFree(parents);if(alpha) cudaFree(alpha);}
};
void* upload_checked_offsets(const sparseMatrix* matrix,int target_bytes) {
    if(!matrix || matrix->row<1 || matrix->numElements<0 || (!matrix->rowPtr && !matrix->rowPtr64)
       || (target_bytes!=4 && target_bytes!=8)) throw std::runtime_error("Invalid GPU CSR upload");
    auto count=std::size_t(matrix->row)+1;
    Array<int> invalid(1);checked(cudaMemset(invalid.p,0,sizeof(int)));
    Array<int> source32;Array<std::int64_t> source64;
    if(matrix->rowPtr64) {source64.allocate(count);checked(cudaMemcpy(source64.p,matrix->rowPtr64,count*8,cudaMemcpyHostToDevice));}
    else {source32.allocate(count);checked(cudaMemcpy(source32.p,matrix->rowPtr,count*4,cudaMemcpyHostToDevice));}
    Array<int> target32;Array<std::int64_t> target64;
    if(target_bytes==8) {
        target64.allocate(count);
        if(source64.p) certify_offsets<<<grid(count),nt>>>(source64.p,target64.p,matrix->row,matrix->numElements,invalid.p);
        else certify_offsets<<<grid(count),nt>>>(source32.p,target64.p,matrix->row,matrix->numElements,invalid.p);
    } else {
        target32.allocate(count);
        if(source64.p) certify_offsets<<<grid(count),nt>>>(source64.p,target32.p,matrix->row,matrix->numElements,invalid.p);
        else certify_offsets<<<grid(count),nt>>>(source32.p,target32.p,matrix->row,matrix->numElements,invalid.p);
    }
    checked(cudaGetLastError());int bad=0;invalid.get(&bad,1);
    if(bad) throw std::runtime_error("Invalid CSR offsets for GPU presolve");
    return target_bytes==8?static_cast<void*>(target64.release()):static_cast<void*>(target32.release());
}
void upload_raw_device(const LP_info_cpu* h,LP_info_gpu* d) {
    if(!h || !h->A || h->m<=0 || h->n<=0 || h->A->numElements<=0) throw std::invalid_argument("invalid raw model");
    ModelOwner owner;auto& out=owner.model;out.m=h->m;out.n=h->n;out.obj_constant=h->obj_constant;
    out.A=new sparseMatrix{};auto* a=out.A;a->row=h->m;a->col=h->n;a->numElements=h->A->numElements;
    if(h->A->rowPtr64) upload(&a->rowPtr64,h->A->rowPtr64,std::size_t(h->m)+1);
    else upload(&a->rowPtr,h->A->rowPtr,std::size_t(h->m)+1);
    upload(&a->colIndex,h->A->colIndex,a->numElements);upload(&a->value,h->A->value,a->numElements);
    if(a->rowPtr64 && !HPRLP_HAS_CUSPARSE_SPMVOP) {
        allocate_model(&a->colIndex64,a->numElements);
        convert<<<grid(a->numElements),nt>>>(a->colIndex,a->colIndex64,a->numElements);checked(cudaGetLastError());
    }
    upload(&out.AL,h->AL,h->m);upload(&out.AU,h->AU,h->m);
    upload(&out.l,h->l,h->n);upload(&out.u,h->u,h->n);upload(&out.c,h->c,h->n);
    *d=owner.release();
}
void prepare_resident_model_with_builders(LP_info_gpu* d,
        bool (*dictionary)(LP_info_gpu*),bool (*operators)(LP_info_gpu*)) {
    if(!d->AT && !build_stable_device_transpose(d->A,&d->AT))
        throw std::runtime_error("device transpose failed");
    // Wide positions use general GPU SpMV, without int32-only encodings.
    if(d->A->rowPtr64) return;
    const long double reserve = 144.0L*d->n + 128.0L*d->m + 1024.0L*1024*1024;
    auto has_capacity = [&]() {
        std::size_t available=0,total=0;
        checked(cudaMemGetInfo(&available,&total));
        return static_cast<long double>(available)>=reserve;
    };
    if(!has_capacity()) {
        std::cout<<"GPU_CAPACITY optional_metadata_skipped reserve_bytes="<<reserve<<'\n';
        return;
    }
    LP_info_gpu staged{};
    staged.m=d->m;staged.n=d->n;staged.obj_constant=d->obj_constant;
    staged.A=d->A;staged.AT=d->AT;staged.c=d->c;
    staged.AL=d->AL;staged.AU=d->AU;staged.l=d->l;staged.u=d->u;
    auto release_metadata=[](LP_info_gpu* model) {
        // Borrowed mandatory CSR/vectors are never freed by this transaction.
        model->A=nullptr;model->AT=nullptr;model->c=nullptr;
        model->AL=nullptr;model->AU=nullptr;model->l=nullptr;model->u=nullptr;
        free_lp_info_on_error(model);
    };
    auto cleanup=hprlp::make_scope_exit([&] {release_metadata(&staged);});
    try {
        dictionary(&staged);
        operators(&staged);
        checked(cudaDeviceSynchronize());
        if(!has_capacity()) {
            std::cout<<"GPU_CAPACITY optional_metadata_rolled_back reserve_bytes="<<reserve<<'\n';
            return;
        }
    } catch(const std::exception& e) {
        // Optional representations must not make a valid mandatory model
        // unsolvable. Thrust and checked allocators use different exception
        // types; certify that the CUDA context is still usable before reuse.
        auto status=cudaDeviceSynchronize();(void)cudaGetLastError();
        if(status!=cudaSuccess && status!=cudaErrorMemoryAllocation) throw;
        std::cerr<<"[warning] Optional GPU metadata failed; retaining general GPU model: "<<e.what()<<'\n';
        return;
    }
    LP_info_gpu old=*d;release_metadata(&old);
    *d=staged;staged=LP_info_gpu{};
}
void prepare_resident_model(LP_info_gpu* d) {
    prepare_resident_model_with_builders(d,prepare_device_packed_dictionary_metadata,
                                          prepare_device_operator_metadata);
}
DeviceStage presolve_device(LP_info_gpu* model,const Options& options) {
    DeviceStage stage;auto& report=stage.report;
    if(model && model->A) report.old_nnz=report.new_nnz=model->A->numElements;
    if(options.backend==Backend::Off) return stage;
    auto begin=Clock::now();report.gpu_used=true;
    try {
        if(!model || !model->A || !model->A->colIndex || model->m<=0 || model->m==INT32_MAX || model->n<=0) {
            report.reason="unsupported_layout";report.total_seconds=elapsed(begin);return stage;
        }
        if(options.max_candidates<1 || options.max_chain<1 || options.max_pair_entries<0 ||
           !std::isfinite(options.min_gain) || options.min_gain<0 || options.min_gain>=1) {
            report.reason="invalid_options";report.total_seconds=elapsed(begin);return stage;
        }
        checked(cudaSetDevice(options.device));
        int m=model->m,n=model->n;auto* a=model->A;
        Array<std::int64_t> wide;
        const std::int64_t* ptr=a->rowPtr64;
        Array<int> flags(m),count(1);Array<Counters> counters(1);checked(cudaMemset(counters.p,0,sizeof(Counters)));
        filter_rows<<<grid(m),nt>>>(m,a->numElements,ptr,a->rowPtr,model->AL,model->AU,flags.p,counters.p);checked(cudaGetLastError());
        std::size_t bytes=0;checked(cub::DeviceReduce::Sum(nullptr,bytes,flags.p,count.p,m));Array<unsigned char> scratch(bytes);
        checked(cub::DeviceReduce::Sum(scratch.p,bytes,flags.p,count.p,m));
        screen_gate<<<1,1>>>(count.p,options.max_candidates,counters.p);checked(cudaGetLastError());
        int eligible=0;count.get(&eligible,1);Counters host;counters.get(&host,1);report.eligible_rows=eligible;
        auto stop=[&](const char* reason) {report.reason=reason;report.screen_seconds=elapsed(begin);report.total_seconds=elapsed(begin);};
        if(host.gate!=Go) {stop(gate_reason(host.gate));return stage;}
        if(!ptr) {wide.allocate(std::size_t(m)+1);convert<<<grid(std::int64_t(m)+1),nt>>>(a->rowPtr,wide.p,std::int64_t(m)+1);checked(cudaGetLastError());ptr=wide.p;}
        Array<int> rows(eligible);
        thrust::counting_iterator<int> ids(0);
        checked(cub::DeviceSelect::Flagged(nullptr,bytes,ids,flags.p,rows.p,count.p,m));scratch.allocate(bytes);
        checked(cub::DeviceSelect::Flagged(scratch.p,bytes,ids,flags.p,rows.p,count.p,m));
        flags.allocate(0);
        Array<unsigned long long> keys_in(eligible),keys(eligible);
        make_keys<<<grid(eligible),nt>>>(eligible,n,rows.p,ptr,a->colIndex,keys_in.p,counters.p);checked(cudaGetLastError());
        checked(cub::DeviceRadixSort::SortKeys(nullptr,bytes,keys_in.p,keys.p,eligible));scratch.allocate(bytes);
        checked(cub::DeviceRadixSort::SortKeys(scratch.p,bytes,keys_in.p,keys.p,eligible));
        Array<Candidate> pairs(eligible);Array<Decision> decisions(eligible);
        make_pairs<<<grid(eligible),nt>>>(eligible,keys.p,ptr,a->value,model->AL,pairs.p,counters.p);checked(cudaGetLastError());
        pair_gate<<<1,1>>>(a->numElements,options.max_pair_entries,counters.p);checked(cudaGetLastError());
        counters.get(&host,1);report.candidate_pairs=host.candidates;
        if(host.gate!=Go) {stop(gate_reason(host.gate));return stage;}
        report.screen_seconds=elapsed(begin);auto validate_start=Clock::now();
        checked(validate_pairs_gpu(eligible,n,pairs.p,ptr,a->colIndex,a->value,decisions.p));
        any_valid_decision<<<grid(eligible),nt>>>(eligible,decisions.p,counters.p);checked(cudaGetLastError());
        accepted_gate<<<1,1>>>(counters.p);checked(cudaGetLastError());counters.get(&host,1);
        report.validation_seconds=elapsed(validate_start);
        if(host.gate!=Go) {report.reason=gate_reason(host.gate);report.total_seconds=elapsed(begin);return stage;}
        auto build_start=Clock::now();
        Array<int> parents(m),alpha(m);Array<std::int64_t> lengths(std::size_t(m)+1),newptr(std::size_t(m)+1);
        checked(cudaMemset(parents.p,255,std::size_t(m)*sizeof(int)));checked(cudaMemset(alpha.p,0,std::size_t(m)*sizeof(int)));
        init_lengths<<<grid(std::int64_t(m)+1),nt>>>(m,ptr,lengths.p);checked(cudaGetLastError());
        select_chains<<<grid(eligible),nt>>>(eligible,keys.p,pairs.p,decisions.p,ptr,options.max_chain,parents.p,alpha.p,lengths.p,counters.p);checked(cudaGetLastError());
        gain_gate<<<1,1>>>(a->numElements,options.min_gain,counters.p);checked(cudaGetLastError());
        counters.get(&host,1);
        if(host.gate!=Go) {report.reason=gate_reason(host.gate);report.total_seconds=elapsed(begin);return stage;}
        const auto total=host.total;
        checked(scan_lengths_gpu(m+1,lengths.p,newptr.p,nullptr,bytes));scratch.allocate(bytes);
        checked(scan_lengths_gpu(m+1,lengths.p,newptr.p,scratch.p,bytes));
        ModelOwner replacement;auto& out=replacement.model;out.m=m;out.n=n;out.obj_constant=model->obj_constant;
        out.A=new sparseMatrix{};out.A->row=m;out.A->col=n;out.A->numElements=total;
        allocate_model(&out.A->colIndex,total);allocate_model(&out.A->value,total);
        if(total<=INT32_MAX) {
            allocate_model(&out.A->rowPtr,std::size_t(m)+1);
            convert<<<grid(std::int64_t(m)+1),nt>>>(newptr.p,out.A->rowPtr,std::int64_t(m)+1);checked(cudaGetLastError());
        } else {
            duplicate(&out.A->rowPtr64,newptr.p,std::size_t(m)+1);
        }
        checked(materialize_gpu(m,eligible,pairs.p,decisions.p,parents.p,ptr,a->colIndex,a->value,newptr.p,out.A->colIndex,out.A->value));
        if(total>INT32_MAX && !HPRLP_HAS_CUSPARSE_SPMVOP) {
            allocate_model(&out.A->colIndex64,total);
            convert<<<grid(total),nt>>>(out.A->colIndex,out.A->colIndex64,total);checked(cudaGetLastError());
        }
        duplicate(&out.AL,model->AL,m);duplicate(&out.AU,model->AU,m);
        duplicate(&out.l,model->l,n);duplicate(&out.u,model->u,n);duplicate(&out.c,model->c,n);
        replace_rhs<<<grid(eligible),nt>>>(eligible,pairs.p,decisions.p,parents.p,out.AL,out.AU);checked(cudaGetLastError());
        prepare_resident_model(&out);checked(cudaDeviceSynchronize());
        auto state=std::make_shared<DeviceState>();
        // Keep only immutable canonical input needed by recovery/KKT. Old
        // transpose and optional operator metadata are released at commit.
        state->original.m=m;state->original.n=n;state->original.obj_constant=model->obj_constant;
        state->original.A=model->A;model->A=nullptr;
        state->original.AL=model->AL;model->AL=nullptr;state->original.AU=model->AU;model->AU=nullptr;
        state->original.l=model->l;model->l=nullptr;state->original.u=model->u;model->u=nullptr;state->original.c=model->c;model->c=nullptr;
        free_lp_info_on_error(model);*model=replacement.release();
        state->parents=parents.release();state->alpha=alpha.release();stage.state=std::move(state);
        report.reason="applied";report.changed_rows=host.changed;report.max_depth=host.max_depth;report.new_nnz=total;
        report.materialize_seconds=elapsed(build_start);
    } catch(const std::exception& e) {
        report.reason="fallback";std::cerr<<"[warning] Device row stage reused its input: "<<e.what()<<'\n';
        // Allocation failures can leave a stale runtime error after temporary
        // owners have freed their storage. Do not poison the reused model.
        (void)cudaDeviceSynchronize();(void)cudaGetLastError();
    }
    report.total_seconds=elapsed(begin);return stage;
}
void print_device_stage(const DeviceStage& stage) {
    auto f=std::cout.flags();auto p=std::cout.precision();const auto& s=stage.report;
    std::cout<<std::defaultfloat<<std::setprecision(12)<<"ROW_SPARSIFY_DEVICE reason="<<s.reason<<" eligible_rows="<<s.eligible_rows
        <<" candidates="<<s.candidate_pairs<<" changed_rows="<<s.changed_rows<<" old_nnz="<<s.old_nnz<<" new_nnz="<<s.new_nnz
        <<" max_chain="<<s.max_depth<<" input_reused="<<!stage.changed()<<" host_matrix_roundtrips=0 host_row_decisions=0"
        <<" screen_seconds="<<s.screen_seconds<<" validation_seconds="<<s.validation_seconds
        <<" materialize_seconds="<<s.materialize_seconds<<" total_seconds="<<s.total_seconds<<'\n';
    std::cout.flags(f);std::cout.precision(p);
}
Validation validate_device(const LP_info_gpu* model,const double* x,const double* y,const double* z) {
    ihpr_time::Span check_time(ihpr_time::Verify);
    Validation result;if(!model || !x || !y || !z || !model->A || !model->A->colIndex) return result;
    int br=std::min(8192,model->m),bc=grid(model->n);
    Array<double> aty(model->n);checked(cudaMemset(aty.p,0,std::size_t(model->n)*sizeof(double)));
    Array<Raw> partials(br+bc),total(1);auto* a=model->A;
    kkt_rows<<<br,nt>>>(model->m,a->rowPtr,a->rowPtr64,a->colIndex,a->value,model->AL,model->AU,x,y,aty.p,partials.p);checked(cudaGetLastError());
    kkt_columns<<<bc,nt>>>(model->n,model->c,model->l,model->u,x,z,aty.p,partials.p+br);checked(cudaGetLastError());
    std::size_t bytes=0;checked(cub::DeviceReduce::Reduce(nullptr,bytes,partials.p,total.p,br+bc,AddRaw{},Raw{}));Array<unsigned char> scratch(bytes);
    checked(cub::DeviceReduce::Reduce(scratch.p,bytes,partials.p,total.p,br+bc,AddRaw{},Raw{}));
    Array<GpuValidation> answer(1);finish_validation<<<1,1>>>(total.p,model->obj_constant,answer.p);checked(cudaGetLastError());
    GpuValidation v;answer.get(&v,1);result.summary.valid=v.valid;
    result.summary.lifted=v.lifted;
    result.summary.primal_objective=v.primal;result.summary.dual_objective=v.dual;
    result.summary.primal_residual=v.rp;result.summary.dual_residual=v.rd;result.summary.objective_gap=v.gap;
    result.cone_violation=v.cone;result.complementarity=v.comp;return result;
}
Validation postsolve_device(const DeviceStage& stage,const double* x,double* y,const double* z) {
    if(!stage.changed()) return {};
    auto& s=*stage.state;Array<double> output(s.original.m);
    checked(cudaMemcpy(output.p,y,std::size_t(s.original.m)*sizeof(double),cudaMemcpyDeviceToDevice));
    recover_rows<<<grid(s.original.m),nt>>>(s.original.m,s.parents,s.alpha,y,output.p);checked(cudaGetLastError());
    auto validation=validate_device(&s.original,x,output.p,z);
    checked(cudaMemcpy(y,output.p,std::size_t(s.original.m)*sizeof(double),cudaMemcpyDeviceToDevice));return validation;
}
Validation check_device_candidate(const DeviceStage& stage,const HPRLP_workspace_gpu* ws,const Scaling_info* scaling) {
    Array<double> x(ws->n),y(ws->m),z(ws->n);
    checked(cudaDeviceSynchronize());
    unscale_candidate<<<grid(std::max(ws->m,ws->n)),nt>>>(ws->m,ws->n,ws->x_bar,ws->y_bar,ws->z_bar,
        scaling->row_norm,scaling->col_norm,scaling->b_scale,scaling->c_scale,x.p,y.p,z.p);checked(cudaGetLastError());
    return postsolve_device(stage,x.p,y.p,z.p);
}
Validation validate_scaled(const LP_info_gpu& raw,const HPRLP_workspace_gpu& ws,const Scaling_info& scaling) {
    Array<double> x(ws.n),y(ws.m),z(ws.n);
    unscale_candidate<<<grid(std::max(ws.m,ws.n)),nt>>>(ws.m,ws.n,ws.x_bar,ws.y_bar,ws.z_bar,
        scaling.row_norm,scaling.col_norm,scaling.b_scale,scaling.c_scale,x.p,y.p,z.p);
    checked(cudaGetLastError());
    return validate_device(&raw,x.p,y.p,z.p);
}
Validation validate_host_vectors_on_device_model(const LP_info_gpu* model,const HPRLP_results& r) {
    if(!r.x || !r.y || !r.z) return {};
    Array<double> x(model->n),y(model->m),z(model->n);
    checked(cudaMemcpy(x.p,r.x,std::size_t(model->n)*sizeof(double),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(y.p,r.y,std::size_t(model->m)*sizeof(double),cudaMemcpyHostToDevice));
    checked(cudaMemcpy(z.p,r.z,std::size_t(model->n)*sizeof(double),cudaMemcpyHostToDevice));
    return validate_device(model,x.p,y.p,z.p);
}
Validation validate_host_on_gpu(const LP_info_cpu* model,const HPRLP_results& r,int device) {
    if(!r.x || !r.y || !r.z) return {};
    checked(cudaSetDevice(device));ModelOwner input;upload_raw_device(model,&input.model);
    return validate_host_vectors_on_device_model(&input.model,r);
}
LP_info_cpu* download_resident_model(const LP_info_gpu* d) {
    auto* a=d->A;std::vector<std::int64_t> ptr(std::size_t(d->m)+1);
    if(a->rowPtr64) checked(cudaMemcpy(ptr.data(),a->rowPtr64,ptr.size()*sizeof(std::int64_t),cudaMemcpyDeviceToHost));
    else {std::vector<int> p(ptr.size());checked(cudaMemcpy(p.data(),a->rowPtr,p.size()*sizeof(int),cudaMemcpyDeviceToHost));std::copy(p.begin(),p.end(),ptr.begin());}
    std::vector<int> ids(a->numElements);std::vector<double> values(a->numElements),al(d->m),au(d->m),l(d->n),u(d->n),c(d->n);
    checked(cudaMemcpy(ids.data(),a->colIndex,ids.size()*sizeof(int),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(values.data(),a->value,values.size()*sizeof(double),cudaMemcpyDeviceToHost));
    for(auto pair:{std::make_pair(al.data(),d->AL),std::make_pair(au.data(),d->AU)}) checked(cudaMemcpy(pair.first,pair.second,std::size_t(d->m)*sizeof(double),cudaMemcpyDeviceToHost));
    for(auto pair:{std::make_pair(l.data(),d->l),std::make_pair(u.data(),d->u),std::make_pair(c.data(),d->c)}) checked(cudaMemcpy(pair.first,pair.second,std::size_t(d->n)*sizeof(double),cudaMemcpyDeviceToHost));
    return create_model_from_arrays64_with_obj_constant(d->m,d->n,a->numElements,ptr.data(),ids.data(),values.data(),al.data(),au.data(),l.data(),u.data(),c.data(),d->obj_constant,false);
}
void download_device_edges(const DeviceStage& stage,std::vector<Edge>& edges) {
    edges.clear();if(!stage.changed()) return;int m=stage.state->original.m;
    std::vector<int> p(m),a(m);checked(cudaMemcpy(p.data(),stage.state->parents,std::size_t(m)*sizeof(int),cudaMemcpyDeviceToHost));
    checked(cudaMemcpy(a.data(),stage.state->alpha,std::size_t(m)*sizeof(int),cudaMemcpyDeviceToHost));
    for(int i=0;i<m;++i) if(p[i]>=0) edges.push_back({i,p[i],a[i]});
}
}}
