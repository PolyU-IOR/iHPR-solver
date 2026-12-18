#include "../../common/ihpr_work.hpp"
#include "structured/horizon.cuh"
#include "../conic_bridge/qp.cuh"

namespace gd::reduced {
__global__ void costs(Model p,Grid g,Box b,const double *offset,double *H,double *c){
    int i=int(idx());if(i>=g.m)return;
    int j=g.x[g.m-g.S+i%g.S];
    if(i<g.S)c[i]=fma(diag(p,j),offset[g.m-g.S+i],p.c[j]);
    if(i<g.T){
        int k=g.u[i];b.g[i]=p.c[k];b.lo[i]=p.l[k];b.hi[i]=p.u[k];
    }
    H[i]*=g.h[i/g.S];
}
__global__ void weighted(Model p,Grid g,double *H){
    int i=int(idx());if(i>=g.m)return;
    H[i]*=sqrt(diag(p,g.x[g.m-g.S+i%g.S]));
}
__global__ void penalty(Model p,Grid g,Box b){
    int i=int(idx());if(i<g.T)b.K[i*(g.T+1)]+=diag(p,g.u[i]);
}
__global__ void trajectory(Model p,Grid g,Box b,Point out,const double *v,double *c){
    int i=int(idx());if(i>=g.n)return;
    if(i<g.T)out.x[g.u[i]]=b.x[i];
    if(i<g.m){
        int j=g.x[i];
        out.x[j]=v[i];
        if(i>=g.m-g.S)c[i%g.S]=fma(diag(p,j),v[i],p.c[j]);
    }
    if(p.l[i]==p.u[i])out.x[i]=p.l[i];
}
__global__ void multipliers(Grid g,Point out,const double *v){
    int i=int(idx());if(i<g.m)out.y[g.row[i]]=v[i];
}
__global__ void normals(Model p,Point out,int *bad){
    int i=int(idx());if(i>=int(p.Q.ncol))return;
    double x=out.x[i],d=fma(diag(p,i),x,p.c[i])-dot(p.AT,i,out.y);
    if(!isfinite(x)||!isfinite(d))reject(bad);
    out.z[i]=x==p.l[i]?x==p.u[i]?d:fmax(0.,d):x==p.u[i]?fmin(0.,d):0.;
}
bool control(Work &w,Model p,Point out,double tol,std::function<bool()> &accept){
    Grid g{};Line line{};
    if(!extract(w,p,g,line))return false;
    int S=g.S,T=g.T,B=blocks(S,32)*32;
    if(w.trace)fprintf(stderr,"Condensed dynamics %d x %d\n",S,T);
    size_t sm=5*S*sizeof(double);
    auto c=w.vec(S),v=w.vec(g.m),H=w.vec(g.m);
    Box b(w,T);
    factor<<<1,1>>>(line,w.bad);
    ++w.ops.factors;
    propagate<<<1,B,sm>>>(line,nullptr,nullptr,nullptr,H,w.bad);
    propagate<<<1,B,sm>>>(line,g.f,nullptr,nullptr,v,w.bad);
    costs<<<blocks(g.m),256>>>(p,g,b,v,H,c);
    w.ops.solves+=2*T;
    w.ops.kernel_launches+=4;
    w.dense();
    w.check();
    double one=1.,zero=0.;
    ok(cublasDgemv(w.h,CUBLAS_OP_T,S,T,&one,H,S,c,1,&one,b.g,1));
    weighted<<<blocks(g.m),256>>>(p,g,H);
    ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,T,S,&one,H,S,&zero,b.K,T));
    penalty<<<blocks(T),256>>>(p,g,b);
    w.ops.kernel_launches+=2;
    return solve(w,b,tol,[&](){
        propagate<<<1,B,sm>>>(line,g.f,g.h,b.x,v,w.bad);
        trajectory<<<blocks(g.n),256>>>(p,g,b,out,v,c);
        transpose<<<1,B,sm>>>(line,c,v,w.bad,nullptr);
        multipliers<<<blocks(g.m),256>>>(g,out,v);
        normals<<<blocks(g.n),256>>>(p,out,w.bad);
        w.ops.solves+=2*T;
        w.ops.kernel_launches+=5;
        w.check();
        return accept();
    });
}
}
#include "structured/field.cuh"
#include "dense_qp.cuh"
#include "../conic_bridge/sparse_newton.cuh"
#include "structured/cartesian.cuh"
#include "graph_correct.cuh"
#include "structured/time_trace.cuh"
namespace gd::reduced::elliptic {
bool harmonic(Work &w,Model p,Point out,double tol,std::function<bool()> &accept){
    Product a{};
    if(!extract(w,p,a))return false;
    constexpr int cap=64;
    if(w.trace)fprintf(stderr,"Condensed product grid %d x %d\n",a.N,a.L);
    Basis basis(w,a,cap);
    Box b(w,a.N+cap,false);
    b.K=w.vec(a.N*a.N);
    cuda_ok(cudaMemsetAsync(b.g+a.N,0,cap*sizeof(double)));
    Iter d(w,b.n);
    basis.build(p,b,d);
    DenseStep graph(w,a.N,cap);
    b.n=a.N;
    while(w.live()){
        int rc=graph.iterate(b,d,basis.f.coeff,tol,[&](){
            basis.recover(p,b,out);
            if(accept())return 1;
            int extra=basis.add(b,d,b.n-a.N,cap,tol);
            b.n+=extra;
            return extra?2:0;
        },2);
        if(rc==1)return true;
        if(!rc){
            bool more=false;
            auto recover=[&](int i,flow::Watch *ctl){
                if(!ready(i,ctl,tol))return false;
                basis.recover(p,b,out);
                if(accept())return true;
                // A converged relaxation may need more state inequalities.
                if(!tight(ctl,tol))return false;
                int extra=basis.add(b,d,b.n-a.N,cap,tol);
                b.n+=extra;
                more=extra>0;
                return more;
            };
            bool verified=polish(w,p,graph,b,d,basis.f.coeff,recover);
            if(!verified)return false;
            if(!more)return true;
            w.ops.corrected=0;
        }
    }
    return false;
}
}
#include "structured/aggregate.cuh"
namespace gd {
bool condensed(const Model& p,Point out,double tol,double seconds,int steps,
               CCDeviceStats &ops,const char *&route,std::function<bool()> accept){
    reduced::Work w(ops,int(ops.steps)+steps,seconds);
    route="HPR_dense";
    if(use_dense(p))return reduced::flow::full(w,p,out,accept);
    route="HPR_network";
    if(p.qc.count)return reduced::flow::optimize(w,p,out,accept);
    route="HPR_aggregate";
    if(p.Q.nnz==p.Q.ncol){
        if(reduced::agg::optimize(w,p,out,accept))return true;
        if(w.h||!w.live()||p.Q.ncol<=p.A.nrow)return false;
        cuda_ok(cudaMemsetAsync(w.bad,0,sizeof(int)));
    }
    route="HPR_line";
    if(p.A.nnz<=6*p.A.nrow&&reduced::control(w,p,out,tol,accept))return true;
    if(w.h||!w.live())return false;
    cuda_ok(cudaMemsetAsync(w.bad,0,sizeof(int)));
    route="HPR_product";
    if(reduced::elliptic::harmonic(w,p,out,tol,accept))return true;
    if(w.h||!w.live())return false;
    cuda_ok(cudaMemsetAsync(w.bad,0,sizeof(int)));
    route="HPR_surface";
    return reduced::surface(w,p,out,tol,accept);
}
}
