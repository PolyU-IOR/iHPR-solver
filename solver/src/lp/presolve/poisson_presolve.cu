#include "poisson_presolve.h"
#include "../kernels/poisson_kernels.cuh"
#include "../state/preprocessing/preprocess.h"
#include "row_sparsify_device.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace hprlp { namespace poisson {
namespace {
void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string("Poisson CUDA: ")+cudaGetErrorString(e));
}
void fft_check(cufftResult e) {
    if(e!=CUFFT_SUCCESS) throw std::runtime_error("Poisson cuFFT error "+std::to_string(int(e)));
}
template<class T> struct Buffer {
    T* p=nullptr;
    Buffer()=default;
    explicit Buffer(std::size_t n) {allocate(n);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() {if(p)cudaFree(p);}
    void allocate(std::size_t n) {check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    T* release() {T* result=p;p=nullptr;return result;}
};
template<class T> T* allocate(std::size_t n) {Buffer<T> b(n);return b.release();}
struct Plan {
    cufftHandle handle=0;
    Plan() {fft_check(cufftCreate(&handle));}
    ~Plan() {if(handle)cufftDestroy(handle);}
    Plan(const Plan&)=delete;
};
struct Inverse {
    int q,side;
    double scale;
    Plan forward,backward;
    Buffer<double> real;
    Buffer<cufftDoubleComplex> frequency;
    Buffer<char> work;
    std::size_t real_count;
    Inverse(int q_,double scale_):q(q_),side(2*(q+1)),scale(scale_),real_count(std::size_t(side)*side*side) {
        std::size_t fw=0,bw=0,free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        const std::size_t complex_count=std::size_t(side)*side*(side/2+1);
        const std::size_t bytes=real_count*sizeof(double)+complex_count*sizeof(cufftDoubleComplex);
        // Leave headroom for the original model, recovery vectors and core.
        if(bytes>free/2) throw std::runtime_error("FFT workspace capacity gate");
        fft_check(cufftSetAutoAllocation(forward.handle,0));
        fft_check(cufftSetAutoAllocation(backward.handle,0));
        fft_check(cufftMakePlan3d(forward.handle,side,side,side,CUFFT_D2Z,&fw));
        fft_check(cufftMakePlan3d(backward.handle,side,side,side,CUFFT_Z2D,&bw));
        check(cudaMemGetInfo(&free,&total));
        if(bytes+std::max(fw,bw)>free*3/4) throw std::runtime_error("FFT plan capacity gate");
        real.allocate(real_count);frequency.allocate(complex_count);
        if(std::max(fw,bw))work.allocate(std::max(fw,bw));
        fft_check(cufftSetWorkArea(forward.handle,work.p));
        fft_check(cufftSetWorkArea(backward.handle,work.p));
    }
    void green() {
        kernels::spectrum(frequency.p,side,scale,false);
        check(cudaGetLastError());
        fft_check(cufftExecZ2D(backward.handle,frequency.p,real.p));
    }
    void recover(const int* locations,const double* values,int count,bool temperature_ids,
                 double* output,bool temperature_layout) {
        check(cudaMemset(real.p,0,real_count*sizeof(double)));
        kernels::odd_rhs(real.p,q,locations,values,count,temperature_ids);
        check(cudaGetLastError());
        fft_check(cufftExecD2Z(forward.handle,real.p,frequency.p));
        kernels::spectrum(frequency.p,side,scale,true);
        check(cudaGetLastError());
        fft_check(cufftExecZ2D(backward.handle,frequency.p,real.p));
        kernels::extract(real.p,q,output,temperature_layout);
        check(cudaGetLastError());
    }
};
struct ModelOwner {
    LP_info_gpu model{};
    ~ModelOwner() {free_lp_info_on_error(&model);}
};
bool enabled() {
    const char* value=std::getenv("HPRLP_POISSON_PRESOLVE");
    if(!value || !std::strcmp(value,"1"))return true;
    if(std::strcmp(value,"0"))std::cerr<<"[warn] HPRLP_POISSON_PRESOLVE expects 0 or 1; stage disabled\n";
    return false;
}
int shape(const LP_info_gpu* o) {
    if(!o || !o->A || o->m<=0 || o->n<=0 || !std::isfinite(o->obj_constant) ||
       o->A->numElements!=8LL*o->m)return 0;
    int q=std::lround(std::cbrt(double(o->m)));
    if(1LL*q*q*q!=o->m || 1LL*(q+2)*(q+2)*(q+2)+o->m!=o->n)return 0;
    return q;
}
}
struct State {
    int q=0,m=0,n=0;
    double scale=0;
    Buffer<int> observations,sources;
};

std::shared_ptr<State> presolve(const LP_info_gpu* original,LP_info_gpu* output) {
    if(!output || !enabled())return {};
    int q=shape(original);if(!q)return {};
    auto start=std::chrono::steady_clock::now();
    try {
        Buffer<int> counts(3);Buffer<double> scale(1);
        check(cudaMemset(counts.p,0,3*sizeof(int)));
        kernels::certify(*original,q,scale.p,counts.p);
        check(cudaGetLastError());
        int h[3]={};double coefficient=0;
        check(cudaMemcpy(h,counts.p,sizeof(h),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&coefficient,scale.p,sizeof(double),cudaMemcpyDeviceToHost));
        if(h[0]) {std::cout<<"POISSON_GPU skip=structure_or_bounds\n";return {};}
        const std::int64_t nnz=std::int64_t(h[1])*h[2];
        // Bound dense growth, CSR int32 arithmetic and optional allocation.
        if(!h[1] || !h[2] || nnz>16000000 || nnz*2>=original->A->numElements) {
            std::cout<<"POISSON_GPU skip=reduction_size\n";return {};
        }
        auto state=std::make_shared<State>();state->q=q;state->m=h[1];state->n=h[2];state->scale=coefficient;
        state->observations.allocate(h[1]);state->sources.allocate(h[2]);
        kernels::maps(*original,q,state->observations.p,state->sources.p);
        check(cudaGetLastError());
        ModelOwner owner;auto& r=owner.model;r.m=h[1];r.n=h[2];r.obj_constant=original->obj_constant;
        r.A=new sparseMatrix{};r.A->row=r.m;r.A->col=r.n;r.A->numElements=nnz;
        r.A->rowPtr=allocate<int>(std::size_t(r.m)+1);r.A->colIndex=allocate<int>(nnz);r.A->value=allocate<double>(nnz);
        r.AL=allocate<double>(r.m);r.AU=allocate<double>(r.m);
        r.l=allocate<double>(r.n);r.u=allocate<double>(r.n);r.c=allocate<double>(r.n);
        {
            Inverse inverse(q,coefficient);inverse.green();
            kernels::response(inverse.real.p,q,state->observations.p,state->sources.p,r,*original,counts.p);
            check(cudaGetLastError());
            check(cudaMemcpy(h,counts.p,sizeof(int),cudaMemcpyDeviceToHost));
            if(h[0]) {std::cout<<"POISSON_GPU skip=nonpositive_or_nonfinite_response\n";return {};}
        }
        check(cudaStreamSynchronize(0));
        std::cout<<"POISSON_GPU applied=1 q="<<q<<" scale="<<coefficient
                 <<" rows="<<original->m<<"->"<<r.m<<" cols="<<original->n<<"->"<<r.n
                 <<" nnz="<<original->A->numElements<<"->"<<nnz
                 <<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
        *output=r;owner.model={};
        return state;
    } catch(const std::exception& e) {
        auto status=cudaDeviceSynchronize();
        if(status!=cudaSuccess && status!=cudaErrorMemoryAllocation)throw;
        (void)cudaGetLastError();
        std::cerr<<"[warn] POISSON_GPU fallback=ordinary_presolver reason="<<e.what()<<'\n';
        return {};
    }
}

void postsolve_device(const State& s,const LP_info_gpu* o,
                      const double* xr,const double* yr,const double* zr,
                      double* x,double* y,double* z) {
    if (!o || !o->AT || !xr || !yr || !zr || !x || !y || !z)
        throw std::invalid_argument("invalid Poisson device recovery input");
    check(cudaMemset(x,0,std::size_t(o->n)*sizeof(double)));
    int p=s.q+2,nt=p*p*p;
    {
        Inverse inverse(s.q,s.scale);
        inverse.recover(s.sources.p,xr,s.n,false,x,true);
        inverse.recover(s.observations.p,yr,s.m,true,y,false);
    }
    kernels::scatter_sources(nt,s.sources.p,xr,s.n,x);
    kernels::recover_z(*o,y,z);
    kernels::scatter_z(nt,s.sources.p,zr,s.n,z);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(0));
    std::cout << "POISSON_GPU postsolve=restored_original device_handoff=1\n";
}

bool postsolve(const State& s,const LP_info_gpu* o,HPRLP_results* result) {
    if(!o || !o->AT || !result || !result->x || !result->y || !result->z)return false;
    try {
        Buffer<double> xr(s.n),yr(s.m),zr(s.n),x(o->n),y(o->m),z(o->n);
        check(cudaMemcpy(xr.p,result->x,std::size_t(s.n)*sizeof(double),cudaMemcpyHostToDevice));
        check(cudaMemcpy(yr.p,result->y,std::size_t(s.m)*sizeof(double),cudaMemcpyHostToDevice));
        check(cudaMemcpy(zr.p,result->z,std::size_t(s.n)*sizeof(double),cudaMemcpyHostToDevice));
        postsolve_device(s,o,xr.p,yr.p,zr.p,x.p,y.p,z.p);
        using Host=std::unique_ptr<double,decltype(&std::free)>;
        Host hx(static_cast<double*>(std::malloc(std::size_t(o->n)*sizeof(double))),&std::free);
        Host hy(static_cast<double*>(std::malloc(std::size_t(o->m)*sizeof(double))),&std::free);
        Host hz(static_cast<double*>(std::malloc(std::size_t(o->n)*sizeof(double))),&std::free);
        if(!hx || !hy || !hz)throw std::bad_alloc();
        check(cudaMemcpy(hx.get(),x.p,std::size_t(o->n)*sizeof(double),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(hy.get(),y.p,std::size_t(o->m)*sizeof(double),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(hz.get(),z.p,std::size_t(o->n)*sizeof(double),cudaMemcpyDeviceToHost));
        std::free(result->x);std::free(result->y);std::free(result->z);
        result->x=hx.release();result->y=hy.release();result->z=hz.release();
        return true;
    } catch(const std::exception& e) {
        auto status=cudaDeviceSynchronize();
        if(status!=cudaSuccess && status!=cudaErrorMemoryAllocation)throw;
        (void)cudaGetLastError();
        std::cerr<<"[warn] Poisson postsolve failed: "<<e.what()<<'\n';return false;
    }
}
}}
