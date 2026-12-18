#pragma once
#include "modal.cuh"
#include <memory>

namespace gd::reduced {
struct CG {
    int m;
    double *p,*r,*z,*scale,*sol,*defect,*force,*q,*scratch;
    double *value;
    int *done;
    CG(Work& w,int P,int F):m(P+F),p(w.vec(m)),r(w.vec(m)),z(w.vec(m)),scale(w.vec(m)),
      sol(w.vec(m)),defect(w.vec(P)),force(w.vec(P)),q(w.vec(P)),scratch(w.vec(P)),
      value(w.vec(3)),done(w.mem.alloc<int>(1)){}
};
using flow::sum;
__global__ void initialize(Mesh a,Model p,Box b,Iter d,CG h,const double *scale){
    int i=int(idx());if(i>=a.P)return;
    auto g=a.g;int j=g.u[i],k=g.x[a.trace(i)],l=i+a.P;
    b.lo[i]=p.l[j];b.hi[i]=p.u[j];b.lo[l]=p.l[k];b.hi[l]=p.u[k];
    b.x[i]=project(0.,b.lo[i],b.hi[i]);b.x[l]=project(0.,b.lo[l],b.hi[l]);
    b.g[i]+=p.c[j];h.q[i]=diag(p,j);
    d.base[i]=h.q[i]>0?h.q[i]:fmax(1e-8,1e-3*fabs(b.g[i]));
    d.base[l]=d.base[i]/fmax(1e-14,g.h[i]*g.h[i]*scale[i%a.K]);
}
__global__ void mismatch(Mesh a,Box b,CG h){
    int i=int(idx());if(i>=a.P)return;
    h.defect[i]=h.z[i+a.F]-b.x[i+a.P];
    h.z[i+a.F]=-b.z[i+a.P];
}
__global__ void force(Mesh a,Box b,Iter d,CG h,double tol,int *keep){
    int i=int(idx());if(i>=a.P)return;
    double r=h.force[i]=b.z[i]-fma(h.q[i],b.x[i],b.g[i])-h.scratch[i];
    h.scratch[i]=r/(h.q[i]+d.d[i]);
    if(!(fabs(r)<=tol*(1.+fabs(b.g[i])+fabs(b.z[i])))||
       !(fabs(h.defect[i])<=tol*(1.+fabs(b.x[i+a.P]))))reject(keep);
}
__global__ void begin(Mesh a,Iter d,CG h,const double *instant){
    double s=0.;
    for(int i=threadIdx.x;i<h.m;i+=256){
        int j=i-a.F;
        if(j>=0){
            h.r[i]+=h.defect[j];
            double t=a.g.h[j];
            h.scale[i]=1./(1./d.d[a.P+j]+t*t*instant[j%a.K]/(d.d[j]+h.q[j]));
        }else h.scale[i]=1.;
        h.sol[i]=0.;
        h.p[i]=h.scale[i]*h.r[i];
        s=fma(h.r[i],h.p[i],s);
    }
    s=sum(s);
    if(!threadIdx.x){
        h.value[2]=0.;h.value[0]=s;h.value[1]=fmax(1e-29,1e-20*s);
        *h.done=!isfinite(s)?-1:s<=h.value[1];
    }
}
__global__ void scale_control(Mesh a,Iter d,CG h){
    int j=int(idx());if(j<a.P)h.scratch[j]/=h.q[j]+d.d[j];
}
// For a strictly interior step, bound the directional error by
// five percent of the nearest box face in scaled coordinates.
__global__ void energy_limit(int n,Box b,Iter d,CG h){
    double bound=INFINITY;
    for(int i=threadIdx.x;i<2*n;i+=32){
        double dist=fmin(b.x[i]-b.lo[i],b.hi[i]-b.x[i]);
        double weight=d.d[i]+(i<n?h.q[i]:0.);
        bound=dist>0.?fmin(bound,weight*dist*dist):0.;
    }
    for(int i=16;i;i/=2)bound=fmin(bound,__shfl_down_sync(0xffffffffu,bound,i));
    if(!threadIdx.x&&isfinite(bound))h.value[2]=.0025*bound;
}
__device__ double energy(Mesh a,Iter d,int i,double residual){
    return (i<a.F?1.:d.d[a.P+i-a.F])*residual*residual;
}
// Re-evaluate the residual with the full terminal and trace operators.
// A recursive residual alone cannot accept an early direction.
__global__ void verify_step(Mesh a,Iter d,CG h){
    double e=0.;
    for(int i=threadIdx.x;i<h.m;i+=256){
        int j=i-a.F;
        double r=j<0?h.z[i]-h.sol[i]:h.z[i]+h.defect[j]-d.r[a.P+j];
        e+=energy(a,d,i,r);
    }
    e=sum(e);
    if(!threadIdx.x&&!(e<=h.value[2]))*h.done=0;
}
__global__ void cg_step(Mesh a,Iter d,CG h){
    if(*h.done)return;
    double s=0.,old=h.value[0];
    for(int i=threadIdx.x;i<h.m;i+=256){
        h.z[i]+=i<a.F?h.p[i]:h.p[i]/d.d[a.P+i-a.F];
        s=fma(h.p[i],h.z[i],s);
    }
    s=sum(s);
    if(!(s>0.&&isfinite(s))){if(!threadIdx.x)*h.done=-1;return;}
    double alpha=old/s,e=0.;
    s=0.;
    for(int i=threadIdx.x;i<h.m;i+=256){
        h.sol[i]=fma(alpha,h.p[i],h.sol[i]);
        double z=h.r[i]=fma(-alpha,h.z[i],h.r[i]);
        s=fma(z,z*h.scale[i],s);
        if(h.value[2]>0.)e+=energy(a,d,i,z);
    }
    s=sum(s);
    if(h.value[2]>0.)e=sum(e);
    for(int i=threadIdx.x;i<h.m;i+=256)h.p[i]=fma(s/old,h.p[i],h.r[i]*h.scale[i]);
    if(!threadIdx.x){
        h.value[0]=s;
        *h.done=!isfinite(s)?-1:s<=h.value[1]?1:(h.value[2]>0.&&e<=h.value[2]?2:0);
    }
}
__global__ void increment(Mesh a,Iter d,CG h){
    int i=int(idx());if(i>=a.P)return;
    d.r[i]=(h.force[i]-h.scratch[i])/(h.q[i]+d.d[i]);
    d.r[a.P+i]=h.sol[a.F+i]/d.d[a.P+i];
}

inline bool direct_trace(Mesh a){
    size_t entries=size_t(a.P)*std::max(a.F,a.P),free=0,total=0;
    if(entries>(1u<<29))return false;
    cuda_ok(cudaMemGetInfo(&free,&total));
    // Four live arrays plus factor workspace, state and allocator margin.
    return entries<=free/(8*sizeof(double));
}
// 1 means converged, 0 requests a direct factor, -1 rejects curvature.
inline int trace_step(Response &op,Iter d,CG h,const Box *interior=nullptr){
    auto &w=op.w;auto a=op.a;int G=blocks(a.P);
    op.apply(h.scratch,h.r);
    begin<<<1,256>>>(a,d,h,op.scale);w.ops.kernel_launches++;
    if(interior){energy_limit<<<1,32>>>(a.P,*interior,d,h);++w.ops.kernel_launches;}
    int used=0;
    while(used<160){
        op.adjoint(h.p,h.scratch);
        scale_control<<<G,256>>>(a,d,h);
        op.apply(h.scratch,h.z);
        cg_step<<<1,256>>>(a,d,h);w.ops.kernel_launches+=2;
        if(++used%8)continue;
        int flag=read_control(h.done);
        if(flag<0)return -1;
        if(flag||!w.live())break;
    }
    int done=read_control(h.done);
    if(auto c=ihpr_console::active;c&&c->detailed())
        c->note(ihpr_console::Text("  Inner PCG  Iterations %d    Status %d",used,done));
    else if(w.trace)fprintf(stderr,"Response %zu PCG %d status %d\n",w.ops.steps,used,done);
    if(done<0)return -1;
    if(!done)return 0;
    op.adjoint(h.sol,h.scratch);
    increment<<<G,256>>>(a,d,h);
    ++w.ops.solves;++w.ops.kernel_launches;
    if(done==2){
        op.apply(d.r,h.z);
        verify_step<<<1,256>>>(a,d,h);++w.ops.kernel_launches;
        if(!read_control(h.done))return 0;
    }
    return 1;
}

// If PCG stalls, use the primal Schur complement on the same input
// space. T maps inputs to the weighted terminal state, L to observed
// traces. No trajectory-sized matrix or factor is needed.
template<bool terminal> __global__ void response_matrix(Mesh a,const double *W,const double *J,
                       const double *H,const double *root,double *A){
    const int k=int(idx()),m=terminal?a.F:a.P,i=k%m,j=k/m;
    if(j>=a.P)return;
    const int K=a.K,row=terminal?i%a.R:i%K+1;
    const int base=terminal?i/a.R:a.g.S+i/K;
    double v=0.;
    if(terminal||i/K>=j/K){
        const double *h=H+base*a.P+j/K*K,*c=J+(j%K)*K;
        for(int t=0;t<K;t++)v=fma(W[t*a.R+row]*c[t],h[t],v);
    }
    A[k]=v*a.g.h[j]*(terminal?root[i]:1.);
}
__global__ void weight_trace(int n,CG h,Iter d,const double *K,const double *trace,
                             double *tmp,double *out){
    int i=int(idx());if(i>=n*n)return;
    tmp[i]=sqrt(d.d[n+i%n])*trace[i];
    if(i%n>=i/n)out[i]=K[i]+(i%(n+1)==0?h.q[i/n]+d.d[i/n]:0.);
}
__global__ void shift_trace(int n,CG h,Iter d){
    int i=int(idx());if(i>=n)return;
    d.r[i]=h.force[i];
    h.scratch[i]=h.defect[i]*d.d[n+i];
    d.r[n+i]=h.defect[i];
}
struct TraceStep: DenseStep {
    double *K,*trace,*tmp;
    int epoch=-1;
    explicit TraceStep(Response &op):DenseStep(op.w,op.P),K(w.vec(n*n)),
        trace(w.vec(n*n)),tmp(w.vec(n*std::max(n,op.F))){
        response_matrix<true><<<blocks(n*op.F),256>>>(op.a,op.W,op.J,op.H,op.root,tmp);
        response_matrix<false><<<blocks(n*n),256>>>(op.a,op.W,op.J,op.H,op.root,trace);
        gram(op.F,K,0.);
        w.ops.kernel_launches+=2;
    }
    void gram(int rows,double *out,double beta){
        double one=1.;
        ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,n,rows,&one,tmp,rows,&beta,out,n));
    }
    void solve(CG h,Iter d,int current){
        if(epoch!=current){
            weight_trace<<<blocks(n*n),256>>>(n,h,d,K,trace,tmp,L);
            gram(n,L,1.);
            chol(n,L);epoch=current;++w.ops.kernel_launches;
        }
        shift_trace<<<blocks(n),256>>>(n,h,d);
        mv(n,trace,h.scratch,d.r,true,-1.);
        apply(n,L,d.r);
        mv(n,trace,d.r,d.r+n);
        w.ops.kernel_launches++;w.check();
    }
};

// Pass both directions through the same terminal and trace factor.
// The original HPR pair is restored on a rejection.
__global__ void trace_residual(int n,CG h,double *r,bool apply){
    int i=int(idx());if(i>=n)return;
    if(apply){h.force[i]=-r[i];h.defect[i]=r[n+i];}
    else{r[i]=-h.force[i];r[n+i]=h.defect[i];}
}
// Test strict feasibility on one line in the graph of the trace operator.
// The endpoints in control space are the projected origin and a damped
// HPR shadow.  b.x and b.z refer to the private correction buffers.
__global__ void endpoints(int n,Box b,const double *x){
    int i=int(idx());if(i>=n)return;
    double l=b.lo[i],u=b.hi[i],p=project(0.,l,u);
    double q=isfinite(l)?(isfinite(u)?.5*l+.5*u:fmax(p,l+1.)):
                         (isfinite(u)?fmin(p,u-1.):0.);
    b.x[i]=p;b.z[i]=.5*(q+x[i]);
}
__global__ void segment(Box b,const double *left,const double *right,double *t){
    double lo=0.,hi=1.;
    int n=b.n/2;
    for(int i=threadIdx.x;i<b.n;i+=32){
        double x=i<n?b.x[i]:left[i-n],y=i<n?b.z[i]:right[i-n];
        double d=y-x,l=b.lo[i],u=b.hi[i];
        if(!(l<u&&isfinite(d))){hi=-1.;break;}
        if(!d){
            if(!(l<x&&x<u))hi=-1.;
        }else{
            lo=fmax(lo,((d>0?l:u)-x)/d);
            hi=fmin(hi,((d>0?u:l)-x)/d);
        }
    }
    for(int s=16;s;s/=2){
        lo=fmax(lo,__shfl_down_sync(0xffffffffu,lo,s));
        hi=fmin(hi,__shfl_down_sync(0xffffffffu,hi,s));
    }
    if(!threadIdx.x)*t=lo<hi?.5*(lo+hi):-1.;
}
__global__ void blend(Box b,const double *left,const double *right,const double *t,int *bad){
    int i=int(idx());if(i>=b.n)return;
    int n=b.n/2;
    double x=i<n?b.x[i]:left[i-n],y=i<n?b.z[i]:right[i-n];
    double v=b.x[i]=fma(*t,y-x,x);
    if(!(*t>0&&b.lo[i]<v&&v<b.hi[i]))reject(bad);
    b.z[i]=0.;
}
inline bool interior_graph(Response &op,Box b,CG h,const double *x){
    auto l=h.sol+op.F,r=h.r+op.F;
    endpoints<<<blocks(op.P),256>>>(op.P,b,x);
    op.apply(b.x,h.sol);
    op.apply(b.z,h.r);
    segment<<<1,32>>>(b,l,r,h.value);
    cuda_ok(cudaMemsetAsync(h.done,0,sizeof(int)));
    blend<<<blocks(b.n),256>>>(b,l,r,h.value,h.done);
    op.w.ops.kernel_launches+=3;
    return !read_control(h.done);
}

inline bool trace_correct(Response &op,Box b,Iter d,CG h,Model p,Point out,double *v,double *c,
                          int *keep,double tol,std::function<bool()> &accept,
                          std::unique_ptr<TraceStep> &dense){
    auto &w=op.w;auto a=op.a;
    auto oldx=b.x,oldz=b.z;
    b.x=w.vec(b.n);b.z=w.vec(b.n);
    bool feasible=interior_graph(op,b,h,oldx);
    if(w.trace)fprintf(stderr,"Interior graph %d\n",int(feasible));
    int epoch=64,G=blocks(a.P);
    auto evaluate=[&](){
        op.apply(b.x,h.z);
        mismatch<<<G,256>>>(a,b,h);
        op.adjoint(h.z,h.scratch);
        force<<<G,256>>>(a,b,d,h,INFINITY,keep);
        w.ops.kernel_launches+=2;
    };
    if(feasible)evaluate(); // Use the initial tracking gradient in the opening.
    else{
        cuda_ok(cudaMemcpyAsync(b.x,oldx,b.n*sizeof(double),cudaMemcpyDeviceToDevice));
        cuda_ok(cudaMemcpyAsync(b.z,oldz,b.n*sizeof(double),cudaMemcpyDeviceToDevice));
        if(!dense){
            if(!direct_trace(a))return false;
            dense=std::make_unique<TraceStep>(op);
        }
    }
    return flow::correct(w,p,flow::Resources(a.P,b,d),false,d.r,[&](){
        evaluate();
        trace_residual<<<G,256>>>(a.P,h,d.r,false);++w.ops.kernel_launches;
    },[&](bool reuse){
        trace_residual<<<G,256>>>(a.P,h,d.r,true);
        ++w.ops.kernel_launches;
        if(!reuse)++epoch;
        if(!dense){
            cuda_ok(cudaMemcpyAsync(h.scratch,h.force,a.P*sizeof(double),cudaMemcpyDeviceToDevice));
            scale_control<<<G,256>>>(a,d,h);++w.ops.kernel_launches;
            int rc=trace_step(op,d,h,feasible?&b:nullptr);
            if(!rc&&direct_trace(a))dense=std::make_unique<TraceStep>(op);
            require(rc>0||dense,"unresolved trace correction");
        }
        if(dense)dense->solve(h,d,epoch);
    },[&](int i,flow::Watch *ctl){
        if(!ready(i,ctl,tol))return false;
        recover(op,p,b,out,v,c);
        return accept();
    },feasible?h.force:nullptr);
}

inline bool surface(Work &w,Model p,Point out,double tol,std::function<bool()> &accept){
    Mesh a{};
    if(!extract_surface(w,p,a))return false;
    if(w.trace)fprintf(stderr,"Condensed surface %d x %d x %d\n",a.g.S,a.R,a.g.T);
    Response op(w,a,p);
    Box b(w,2*a.P,false);
    Iter d(w,b.n);
    CG h(w,a.P,a.F);
    int G=blocks(a.P),N=blocks(b.n);
    op.adjoint(op.lin,b.g,false);
    initialize<<<G,256>>>(a,p,b,d,h,op.scale);w.ops.kernel_launches++;
    double *v=w.vec(a.g.m),*c=w.vec(a.F);
    int *keep=w.mem.alloc<int>(1);
    std::unique_ptr<TraceStep> dense;
    double scale=.25;
    for(int epoch=0;epoch<40&&w.live();++epoch){
        metric<<<N,256>>>(b,d,scale);w.ops.kernel_launches++;
        for(int k=0;k<2&&w.live();++k){
            op.apply(b.x,h.z);
            mismatch<<<G,256>>>(a,b,h);
            op.adjoint(h.z,h.scratch);
            cuda_ok(cudaMemsetAsync(keep,0,sizeof(int)));
            force<<<G,256>>>(a,b,d,h,.025*tol,keep);w.ops.kernel_launches+=2;
            if(w.ops.steps&&!read_control(keep)){
                recover(op,p,b,out,v,c);
                if(accept())return true;
                if(scale<=1e-6)return false;
            }
            if(!dense){
                int rc=trace_step(op,d,h);
                if(rc<0)return false;
                if(!rc){
                    if(!direct_trace(a))return false;
                    dense=std::make_unique<TraceStep>(op);
                }
            }
            if(dense)dense->solve(h,d,epoch);
            halpern<<<N,256>>>(b,d,k?.25:2./3.);
            w.hpr_step();++w.ops.kernel_launches;
        }
        if(epoch==1&&w.live()){
            if(trace_correct(op,b,d,h,p,out,v,c,keep,tol,accept,dense))return true;
        }
        scale=std::max(1e-6,.5*scale);
    }
    return false;
}
}
