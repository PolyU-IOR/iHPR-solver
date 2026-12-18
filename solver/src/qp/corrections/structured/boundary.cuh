#pragma once
#include "edge_trace.cuh"
namespace gd::reduced::elliptic {
using flow::Resources;
using flow::System;
__global__ void init(Model p,Lattice d,Resources a,Point warm,const double *adj){
    int i=int(idx());if(i>=d.k)return;
    auto b=a.box;auto e=d.face[i];int j=i+d.k;
    auto &c=a.cone[i];
    double h=b.K[i*(d.k+1)]+=diag(p,e.b),q=diag(p,e.u);
    for(int t=0;t<2;++t){
        int l=t?j:i,v=t?e.u:e.b;
        b.lo[l]=p.l[v];b.hi[l]=p.u[v];
        b.x[l]=project(warm.x[v],b.lo[l],b.hi[l]);b.z[l]=warm.z[v];
    }
    b.g[i]=fma(e.gain,adj[e.k],p.c[e.b]);b.g[j]=p.c[e.u];
    double u=a.it.base[i]=h>0.?h:1.;
    a.it.base[j]=q>0.?q:u;
    c.unit=sqrt(a.it.base[j])/fabs(e.control);
    c.b=c.unit*fma(e.observe,d.a.rhs[e.k],p.qc.offset[i]);
    int r=int(p.row_cone_offsets[i]);
    c.lambda=fmax(0.,(warm.y[r]+warm.y[r+1])/c.unit);
    c.slack=0.;
}
__global__ void units(Lattice d,Resources a){
    int i=int(idx());if(i<d.k*d.k)a.A[i]*=a.cone[i/d.k].unit;
}
__global__ void equations(Model p,Lattice d,Resources a,double *r,bool prepare){
    int i=int(idx());if(i>=d.k)return;
    auto b=a.box;auto e=d.face[i];int j=i+d.k;
    auto c=a.cone[i];double x=b.x[i],u=b.x[j],v=c.unit*e.control;
    double g=e.quadratic*x;
    if(prepare){
        r[i]=b.g[i]-b.z[i]+c.unit*(g+e.linear)*c.lambda;
        r[j]=fma(diag(p,e.u),u,b.g[j]-b.z[j])+v*c.lambda;
        r[j+d.k]=c.b+c.slack+v*u+c.unit*x*(.5*g+e.linear);
        a.rhs[i]=c.lambda;
    }else{
        double inv=a.inv[j]=1./(a.it.d[j]+diag(p,e.u));
        a.inv[i]=a.it.d[i]+c.unit*c.lambda*e.quadratic;
        double scale=a.delta[j]=1./sqrt(1./c.rho+v*v*inv);
        a.delta[i]=c.unit*(g+e.linear);
        a.rhs[i]=scale*(r[j+d.k]-v*inv*r[j]);
        a.it.r[i]=-r[i];
    }
}
__global__ void gradient(Lattice d,Resources a){
    int k=d.k,i=int(idx());if(i>=k*k)return;
    a.G[i]=(a.A[i]+(i%(k+1)==0?a.delta[i/k]:0.))*a.delta[k+i/k];
}
__global__ void add_cost(Lattice d,Resources a,double *L){
    int k=d.k,i=int(idx());if(i<k*k)L[i]+=a.box.K[i]+(i%(k+1)==0?a.inv[i/k]:0.);
}
__global__ void complete(Lattice d,Resources a,double *r){
    int i=int(idx());if(i>=d.k)return;
    auto &c=a.cone[i];int j=d.k+i;
    c.hat=a.delta[j]*a.rhs[i];
    a.it.r[j]=-a.inv[j]*fma(c.unit*d.face[i].control,c.hat,r[j]);
}
__global__ void load(Model p,Lattice d,Resources a,double *f,double *v,Point out){
    int i=int(idx());if(i>=d.k)return;
    auto e=d.face[i];auto c=a.cone[i];auto b=a.box;
    atomicAdd(f+e.k,e.gain*b.x[i]);
    atomicAdd(v+e.k,e.observe*c.unit*c.lambda);
    out.x[e.b]=b.x[i];out.x[e.u]=b.x[i+d.k];
    out.z[e.b]=b.z[i];out.z[e.u]=b.z[i+d.k];
}
__global__ void apply_state(Model p,Lattice d,double *f,double *v,Point out){
    int i=int(idx());if(i>=d.a.J)return;
    int x=d.a.x[i];
    out.x[x]=f[i];out.z[x]=0.;
    v[i]+=fma(d.scale[3],f[i],p.c[x]);
}
__global__ void data(Model p,Lattice d,double *h){
    int i=int(idx());if(i<d.a.J)h[i]=p.c[d.a.x[i]];
}
__global__ void price(Lattice d,const double *v,Point out){
    int i=int(idx());if(i<d.a.J)out.y[d.a.id(i)]=v[i];
}
bool boundary(Work &w,Model p,Point warm,Point out,Lattice d,std::function<bool()> &accept){
    int k=d.k,m=d.a.J,M=blocks(m),K=blocks(k),B=blocks(k*k);
    if(w.trace)fprintf(stderr,"Condensed faces %d x %d, %d controls\n",d.a.N,d.a.L,k);
    Traces op(w,d);
    System s{};s.n=2*k;s.k=s.m=k;
    Resources a(w,s,0,true);
    auto r=w.vec(3*k),f=w.vec(m),v=w.vec(m);
    a.A=w.vec(k*k);a.G=w.vec(k*k);a.box.K=w.vec(k*k);a.rhs=w.vec(k);
    op.build(a.A,a.box.K);
    d.a.c=w.vec(m);
    data<<<M,256>>>(p,d,d.a.c);
    op.inverse(d.a.rhs);
    linear_rhs<<<M,256>>>(d,f);
    op.inverse(f);
    init<<<K,256>>>(p,d,a,warm,f);
    units<<<B,256>>>(d,a);
    w.ops.kernel_launches+=4;
    DenseStep factor(w,k);
    double one=1.,zero=0.;
    return flow::correct(w,p,a,true,r,[&](){
        equations<<<K,256>>>(p,d,a,r,true);
        factor.mv(k,a.box.K,a.box.x,r);
        factor.mv(k,a.A,a.rhs,r);
        factor.mv(k,a.A,a.box.x,r+2*k,true);
        w.ops.kernel_launches++;w.ops.q_calls++;w.ops.a_calls++;w.ops.at_calls++;
    },[&](bool reuse){
        equations<<<K,256>>>(p,d,a,r,false);
        if(!reuse){
            gradient<<<B,256>>>(d,a);
            ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,k,k,&one,a.G,k,&zero,factor.L,k));
            add_cost<<<B,256>>>(d,a,factor.L);
            factor.chol(k,factor.L);w.ops.kernel_launches+=2;
        }
        factor.mv(k,a.G,a.rhs,a.it.r,false,-1.);
        factor.apply(k,factor.L,a.it.r);
        factor.mv(k,a.G,a.it.r,a.rhs,true);
        complete<<<K,256>>>(d,a,r);w.ops.kernel_launches+=2;
    },[&](int iter,flow::Watch*){
        if(iter<5)return false;
        cuda_ok(cudaMemsetAsync(v,0,m*sizeof(double)));
        // The inverse of the right-hand side is already stored.
        cuda_ok(cudaMemsetAsync(f,0,m*sizeof(double)));
        load<<<K,256>>>(p,d,a,f,v,out);
        op.inverse(f);
        ok(cublasDaxpy(w.h,m,&one,d.a.rhs,1,f,1));
        apply_state<<<M,256>>>(p,d,f,v,out);
        op.inverse(v);
        price<<<M,256>>>(d,v,out);
        flow::lift<<<K,256>>>(p,s,a,out,w.bad);
        w.ops.kernel_launches+=4;
        w.check();
        return accept();
    });
}
}
