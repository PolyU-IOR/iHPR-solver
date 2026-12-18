#pragma once
#include "../../common/ihpr_work.hpp"
#include "../linear/dense.cuh"
#include "../hpr/loop.cuh"

namespace conic {
// Solve a linear objective on a full-row-rank affine section of one
// Lorentz cone. The same equations apply after primal-dual exchange.
inline bool has_section(const Data& a){
    auto b=a.groups.front();
    if(b.kind<Lorentz)b=a.groups.back();
    if(b.kind<Lorentz||b.size!=(b.start?a.m:a.n))return false;
    int m=a.size()-b.size;
    return m>0&&m<b.size&&int64_t(b.size)*m<=300000000&&
        std::all_of(a.groups.begin(),a.groups.end(),[&](Group g){return b.start==g.start||g.kind==Free;});
}
__global__ void system_qr(Model p,Group b,double *A,double *v){
    int n=b.size,m=p.N-n,j=blockIdx.x;
    int f=b.start?0:n;
    if(j<m){
        int i=f+j;
        for(int k=p.ptr[i]+threadIdx.x;k<p.ptr[i+1];k+=blockDim.x)
            atomicAdd(A+j*n+(p.col[k]-b.start),p.val[k]);
    }
    int i=tid();
    if(i>=n)return;
    v[i]=i<m?p.sign(b.start)*p.q[f+i]:0.;
    v[n+i]=b.kind==Rotated?(i<2?hroot:0.):double(!i);
    v[2*n+i]=p.q[b.start+i];
}
// Two resolvents in the orthogonal basis [R;0]. The cost along
// the range of A' is constant on the affine subspace.
__global__ void qr_hpr(int n,int m,double *v,double *z,double *anchor,int limit,double tol,int *iters){
    auto e=v+n,c=e+n;
    Team<true> team;
    double hh=0,gg=0,eh=0,pg=0,pp=0;
    for(int i=team.lane;i<n;i+=B){
        if(i<m){hh+=sq(v[i]);eh+=e[i]*v[i];}
        else {gg+=sq(c[i]);pg+=e[i]*c[i];pp+=sq(e[i]);}
    }
    hh=team.sum(hh);
    gg=team.sum(gg);
    eh=team.sum(eh);
    pg=team.sum(pg);
    double d=1.-2.*team.sum(pp);
    // At a nonzero complementary boundary pair, the ratio below
    // equals ||u||^2/||v||^2. Use it only to scale the HPR step.
    double sigma=hh>0.&&gg>0.?sqrt(hh/gg):1.;
    double num=fma(2.*eh,eh,-d*hh),den=fma(2.*pg,pg,d*gg);
    if(num>0.&&den>0.&&isfinite(num/den))sigma=sqrt(num/den);
    if(!(sigma>0.&&isfinite(sigma)))sigma=1.;
    tol*=fmin(1.,sigma);
    double head=0.,scale=0.,tail=0.;
    int k=0;
    for(;k<limit;){
        double dot=0.;
        for(int i=team.lane;i<n;i+=B)dot+=e[i]*z[i];
        head=team.sum(dot);
        double r=0.;
        for(int i=team.lane;i<n;i+=B)r+=sq(fma(-head,e[i],z[i]));
        r=team.sum(r);
        Projection pos(head,r);
        scale=pos.head-pos.tail*head;tail=pos.tail;
        double defect=0.;
        for(int i=team.lane;i<n;i+=B){
            double u=fma(scale,e[i],tail*z[i]);
            double w=i<m?v[i]:2*u-z[i]-sigma*c[i];
            defect=fmax(defect,fabs(w-u));
        }
        ++k;
        if(team.sum(defect,true)<=tol||k==limit)break;
        double theta=1./(1.+((k-1)%64+1));
        for(int i=team.lane;i<n;i+=B){
            double u=fma(scale,e[i],tail*z[i]);
            double w=i<m?v[i]:2*u-z[i]-sigma*c[i];
            z[i]+=fma(theta,anchor[i]-z[i],2.*(1.-theta)*(w-u));
            if(k%64==0)anchor[i]=z[i];
        }
    }
    for(int i=team.lane;i<n;i+=B){
        double u=fma(scale,e[i],tail*z[i]);
        v[i]=u;e[i]=(u-z[i])/sigma;c[i]-=e[i];
    }
    if(!team.lane)*iters=k;
}
__global__ void place_solution(Model p,Group b,const double *v,State s){
    int i=tid();if(i>=p.N)return;
    int n=b.size,k=i-b.start;
    if(k>=0&&k<n){s.u[i]=v[k];s.v[i]=v[n+k];}
    else {s.u[i]=-p.sign(b.start)*v[2*n+i-(b.start?0:n)];s.v[i]=0;}
}
struct Library {
    cublasHandle_t handle=nullptr;
    cusolverDnHandle_t solver=nullptr;
    void init(){blas(cublasCreate(&handle));dn(cusolverDnCreate(&solver));}
    ~Library(){if(solver)cusolverDnDestroy(solver);if(handle)cublasDestroy(handle);}
};
inline void section(const Data& a,Model p,Audit& audit,Options opts,Report &report){
    auto start=Clock::now();
    need(has_section(a),"no affine section");
    Group b=a.groups.front().kind>=Lorentz?a.groups.front():a.groups.back();
    int n=b.size,m=p.N-n;
    Pool mem;Library lib;lib.init();
    auto A=mem.alloc<double>(size_t(n)*m,true),v=mem.alloc<double>(3*n);
    auto tau=mem.alloc<double>(m);
    int *info=mem.alloc<int>(1),*iters=mem.alloc<int>(1);
    int na=0,nb=0,nc=0;
    system_qr<<<std::max(m,blocks(n)),B>>>(p,b,A,v);
    auto qr=lib.solver;
    dn(cusolverDnDgeqrf_bufferSize(qr,n,m,A,n,&na));
    dn(cusolverDnDormqr_bufferSize(qr,CUBLAS_SIDE_LEFT,CUBLAS_OP_T,n,2,m,A,n,tau,v+n,n,&nb));
    dn(cusolverDnDormqr_bufferSize(qr,CUBLAS_SIDE_LEFT,CUBLAS_OP_N,n,2,m,A,n,tau,v,n,&nc));
    int size=std::max(na,std::max(nb,nc));
    auto temp=mem.alloc<double>(size);
    dn(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDgeqrf(qr,n,m,A,n,tau,temp,size,info); }));
    need(!read_control(info),"QR failure");
    auto transform=[&](cublasOperation_t op,double *pair){
        dn(cusolverDnDormqr(qr,CUBLAS_SIDE_LEFT,op,n,2,m,A,n,tau,pair,n,temp,size,info));
        need(!read_control(info),"reflector failure");
    };
    auto solve=[&](cublasOperation_t op,double *x){
        blas(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(lib.handle,CUBLAS_FILL_MODE_UPPER,op,CUBLAS_DIAG_NON_UNIT,m,A,n,x,1); }));
    };
    transform(CUBLAS_OP_T,v+n);
    solve(CUBLAS_OP_T,v);
    auto z=mem.alloc<double>(n,true),anchor=mem.alloc<double>(n,true);
    ihpr_console::observe("HPR",0);
    qr_hpr<<<1,B>>>(n,m,v,z,anchor,opts.maxiter,opts.tol*1e-3,iters);
    solve(CUBLAS_OP_N,v+2*n);
    transform(CUBLAS_OP_N,v);
    State s{mem.alloc<double>(p.N),mem.alloc<double>(p.N),nullptr};
    place_solution<<<blocks(p.N),B>>>(p,b,v,s);
    report.check=audit.eval(s);
    report.solves=2;report.factors=1;report.iter=read_control(iters);report.route="hpr_qr";
    ihpr_time::work.task[ihpr_time::HPR].calls+=report.iter;
    ihpr_console::observe("HPR",report.iter,ihpr_console::values(report.check));
    if(!report.check.bad&&!report.check.blocked&&report.check.score<=opts.tol)report.status="OPTIMAL";
    report.solve=elapsed(start);
}
}
