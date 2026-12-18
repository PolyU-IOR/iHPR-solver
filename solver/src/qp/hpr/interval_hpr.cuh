#pragma once
#include "../kernels/merit.cuh"
#include "../../reporting/ihpr_console.hpp"
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <chrono>
#include <cmath>
#include <functional>
#include <cstdio>

namespace gd::reduced {
inline void ok(cublasStatus_t s){require(s==CUBLAS_STATUS_SUCCESS,"cuBLAS");}
inline void ok(cusolverStatus_t s){require(s==CUSOLVER_STATUS_SUCCESS,"cuSOLVER");}
using Clock=std::chrono::steady_clock;
struct Work {
    Pool mem;
    CCDeviceStats &ops;
    Clock::time_point start=Clock::now();
    int limit;
    double seconds;
    int *bad;
    cublasHandle_t h=nullptr;
    cusolverDnHandle_t dn=nullptr;
    bool trace=std::getenv("CONIC_TRACE")!=nullptr&&ihpr_console::verbose();
    Work(CCDeviceStats &o,int n,double s):ops(o),limit(n),seconds(s),bad(mem.alloc<int>(1,true)){}
    void dense(){ok(cublasCreate(&h));ok(cusolverDnCreate(&dn));}
    bool live()const{
        return ops.steps<size_t(limit)&&std::chrono::duration<double>(Clock::now()-start).count()<seconds;
    }
    void check(){require(!read_control(bad),"invalid factor or reconstruction");}
    void hpr_step(){
        ++ops.steps;++ops.projections;
        if(auto c=ihpr_console::active)c->first_order(ops.steps,ops.corrections);
    }
    double *vec(size_t n,bool zero=false){return mem.alloc<double>(n,zero);}
    ~Work(){
        ops.device_bytes=std::max(ops.device_bytes,mem.bytes);
        if(dn)cusolverDnDestroy(dn);
        if(h)cublasDestroy(h);
    }
};
__device__ inline void reject(int *bad){atomicExch(bad,1);}

struct Box {
    int n;
    double *K,*g,*lo,*hi,*x,*z;
    Box(Work& w,int count,bool full=true):n(count),K(full?w.vec(n*n):nullptr),g(w.vec(n)),lo(w.vec(n)),hi(w.vec(n)),
        x(w.vec(n)),z(w.vec(n,true)){}
};
struct Iter {
    double *base,*d,*a,*b,*e,*r;
    explicit Iter(Work& w,int n):base(w.vec(n)),d(w.vec(n)),a(w.vec(n)),b(w.vec(n)),
        e(w.vec(n)),r(w.vec(n)){}
};
__global__ void start(Box p,Iter a){
    int i=int(idx());if(i>=p.n)return;
    double x=p.x[i]=project(0.,p.lo[i],p.hi[i]);
    double d=p.K[(p.n+1)*i];
    a.base[i]=d>0?d:fmax(1.,fabs(p.g[i])/(1+fabs(x)));
}
__device__ double weight(double t,double eps){
    if(!isfinite(t))return 0.;
    double b=fabs(t)*.5/eps;
    double s=fmin(1e4,b+hypot(1.,b));
    return t>0?1/(s*s):s*s;
}
__global__ void metric(Box p,Iter it,double scale){
    int i=int(idx());if(i>=p.n)return;
    double a=it.a[i]=p.x[i],b=it.b[i]=p.z[i],unit=it.base[i];
    double y=a-b/unit,eps=scale*(1+fabs(y));
    it.e[i]=0.;
    it.d[i]=unit*(1e-8+weight(y-p.lo[i],eps)+weight(p.hi[i]-y,eps));
}
__global__ void matrix(Box p,Iter it,double *L){
    int j=int(idx()),n=p.n;
    if(j<n*n&&j%n>=j/n)L[j]=p.K[j]+(j%(n+1)==0?it.d[j/n]:0.);
}
__global__ void right(Box p,Iter it){
    int i=int(idx());
    if(i<p.n)it.r[i]=p.z[i]-p.g[i];
}
__global__ void halpern(Box p,Iter it,double theta){
    int i=int(idx());if(i>=p.n)return;
    double d=it.d[i],a=it.a[i],b=it.b[i];
    double t=b+(it.e[i]=(1.-theta)*fma(-2*d,it.r[i],it.e[i]));
    double l=fma(d,p.lo[i]-a,t),u=fma(d,p.hi[i]-a,t);
    p.x[i]=l>=0?p.lo[i]:u<=0?p.hi[i]:project(a-t/d,p.lo[i],p.hi[i]);
    p.z[i]=l>=0?l:u<=0?u:0.;
}
__global__ void screen(Box p,Iter it,double tol,int *keep){
    int i=int(idx());if(i>=p.n)return;
    double d=it.r[i];
    if(!isfinite(d)||fabs(d)>tol*(1.+fabs(p.g[i])+fabs(p.z[i])))reject(keep);
}

// An affine graph of r extra observations E*u, represented by E'.
// The Schur complement adds one scalar per row to a box resolvent.
__global__ void reciprocal(int r,const double *d,double *S){
    int i=int(idx());if(i<r)S[i*(r+1)]+=1./d[i];
}
__global__ void recover_delta(int r,double *z,const double *d){
    int i=int(idx());if(i<r)z[i]/=d[i];
}
struct DenseStep {
    Work &w;
    int n,capacity,size;
    double *L,*Y,*S,*scratch;
    DenseStep(Work& work,int dim,int m=0):w(work),n(dim),capacity(m),
        L(w.vec(n*n)),Y(w.vec(n*m)),S(w.vec(m*m)){
        ok(cusolverDnDpotrf_bufferSize(w.dn,CUBLAS_FILL_MODE_LOWER,n,L,n,&size));
        if(m){
            int s=0;ok(cusolverDnDpotrf_bufferSize(w.dn,CUBLAS_FILL_MODE_LOWER,m,S,m,&s));
            size=std::max(size,s);
        }
        scratch=w.vec(size);
    }
    void chol(int m,double *F){
        ok(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(w.dn,CUBLAS_FILL_MODE_LOWER,m,F,m,scratch,size,w.bad); }));
        ++w.ops.factors;w.check();
    }
    void apply(int m,double *F,double *x,int count=1){
        ok(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(w.dn,CUBLAS_FILL_MODE_LOWER,m,count,F,m,x,m,w.bad); },count));
        w.ops.solves+=count;
    }
    void mv(int m,const double *E,const double *x,double *y,bool tr=false,double a=1.,double b=1.){
        ok(cublasDgemv(w.h,tr?CUBLAS_OP_T:CUBLAS_OP_N,n,m,&a,E,n,x,1,&b,y,1));
    }
    void form(Box p,Iter it,const double *E){
        const int r=p.n-n;
        Box original=p;original.n=n;
        double one=1.,zero=0.;
        matrix<<<blocks(n*n),256>>>(original,it,L);w.ops.kernel_launches+=2;
        chol(n,L);
        if(r){
            cuda_ok(cudaMemcpyAsync(Y,E,n*r*sizeof(double),cudaMemcpyDeviceToDevice));
            apply(n,L,Y,r);
            ok(cublasDgemm(w.h,CUBLAS_OP_T,CUBLAS_OP_N,r,r,n,&one,E,n,Y,n,&zero,S,r));
            reciprocal<<<blocks(r),256>>>(r,it.d+n,S);++w.ops.kernel_launches;
            chol(r,S);
        }
    }
    void graph(Box p,Iter it,const double *E){
        int r=p.n-n;
        apply(n,L,it.r);
        if(r){
            mv(r,E,it.r,it.r+n,true);
            apply(r,S,it.r+n);
            mv(r,Y,it.r+n,it.r,false,-1.);
            recover_delta<<<blocks(r),256>>>(r,it.r+n,it.d+n);++w.ops.kernel_launches;
        }
    }
    // Outcome 1 accepts. Outcome 2 asks for more rows. Outcome 0 declines.
    template<class Verify> int iterate(Box p,Iter it,const double *E,double tol,Verify verify,int epochs=64){
        const int r=p.n-n,G=blocks(p.n);
        require(r>=0&&r<=capacity,"dense row capacity");
        auto keep=w.bad;
        double one=1.,minus=-1.;
        auto residual=[&](){
            right<<<G,256>>>(p,it);
            ok(cublasDsymv(w.h,CUBLAS_FILL_MODE_LOWER,n,&minus,p.K,n,p.x,1,&one,it.r,1));
            if(r){
                mv(r,E,p.z+n,it.r);
                cuda_ok(cudaMemcpyAsync(it.r+n,p.x+n,r*sizeof(double),cudaMemcpyDeviceToDevice));
                mv(r,E,p.x,it.r+n,true,1.,-1.);
            }
            w.ops.kernel_launches++;w.ops.q_calls++;
        };
        double scale=.25;
        for(int epoch=0;epoch<epochs&&w.live();++epoch){
            metric<<<G,256>>>(p,it,scale);
            form(p,it,E);
            for(int k=0;k<2&&w.live();++k){
                residual();
                graph(p,it,E);
                halpern<<<G,256>>>(p,it,k?.25:2./3.);
                w.hpr_step();++w.ops.kernel_launches;
            }
            w.check();
            residual();
            cuda_ok(cudaMemsetAsync(keep,0,sizeof(int)));
            screen<<<G,256>>>(p,it,.01*tol,keep);++w.ops.kernel_launches;
            int again=read_control(keep);
            cuda_ok(cudaMemsetAsync(keep,0,sizeof(int)));
            if(!again||(capacity&&(epoch==23||epoch==63))){
                if(w.trace)fprintf(stderr,"Condensed HPR shadow, %zu steps with %d graph rows\n",w.ops.steps,r);
                int rc=verify();
                if(rc)return rc;
                if(!again&&scale<=1e-8)return 0;
            }
            scale=std::max(1e-8,scale*.35);
        }
        return 0;
    }
};

template<class Verify> bool solve(Work &w,Box p,double tol,Verify verify){
    Iter it(w,p.n);
    DenseStep step(w,p.n);
    start<<<blocks(p.n),256>>>(p,it);++w.ops.kernel_launches;
    return step.iterate(p,it,nullptr,tol,verify)==1;
}
}
