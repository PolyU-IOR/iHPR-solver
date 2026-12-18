#pragma once
namespace gd::reduced::flow {
// The price of a group is the support of its unit ball. A single
// radial variable keeps the derivative sparse for any group size.
struct Path {
    double mu,step;
    int check,stop;
};
struct Support {
    double *s,*price;
    double3 *poly;
    Path *path;
};
__global__ void axes(Model p,Resources a,Support v,Point warm,int *bad){
    int i=int(idx()),n=a.n;
    if(i<n){
        if(p.l[i]!=-INFINITY||p.u[i]!=INFINITY)reject(bad);
        a.box.x[i]=warm.x[i];
    }
    if(i<a.box.n-n){
        if(!isfinite(p.AL[i])||p.AL[i]!=p.AU[i])reject(bad);
        a.box.z[n+i]=warm.y[i];
    }
    if(i>=a.k)return;
    auto d=p.qc.diagonal;
    double t=-2*p.qc.offset[i];
    if(!(t>0&&isfinite(t))||d.row_ptr[i]==d.row_ptr[i+1])return reject(bad);
    a.cone[i].unit=1./t;
    for(size_t j=d.row_ptr[i];j<d.row_ptr[i+1];++j){
        double s=v.s[d.col_ind[j]]=sqrt(t/d.values[j]);
        if(!(s>0&&isfinite(s)))reject(bad);
    }
}
__device__ double adjoint(Model p,int i,int l,const double *y,double c){
    double t=-c;
    for(size_t j=p.AT.row_ptr[i];j<p.AT.row_ptr[i+1];++j){
        int r=int(p.AT.col_ind[j]);
        if(r<l)t=fma(p.AT.values[j],y[r],t);
    }
    return t;
}
__global__ void support_rows(Model p,Resources a,KKT b,Support v){
    int j=int(idx());if(j>=a.k)return;
    int n=a.n,r=a.box.n+j;
    auto M=b.M;
    int start=M.row[r],end=M.row[r+1]-1;
    double norm=0.,mu=v.path->mu;
    for(int t=start;t<end;t++){
        int i=M.col[t];
        double w=v.price[i]=v.s[i]*adjoint(p,i,b.l,a.box.z+n,p.c[i]);
        norm=fma(w,w,norm);
    }
    double h=a.cone[j].lambda=.5*mu+hypot(.5*mu,sqrt(norm));
    for(int t=start;t<end;t++){
        int i=M.col[t];
        double z=v.price[i]/h;
        a.box.x[i]=v.s[i]*z;
        M.val[t]=-z;
        M.val[M.row[i+1]-1]=-h;
        b.r[i]=0.;
    }
    M.val[end]=.5*mu/(h*h);b.r[r]=0.;
}
__global__ void affine_rows(Model p,Resources a,KKT b,Support v){
    int i=int(idx()),n=a.n;
    if(i>=a.box.n)return;
    int end=b.M.row[i+1]-1;
    // The ridge regularizes a direction. It never changes the certificate.
    constexpr double reg=0x1p-26;
    if(i<n){
        if(v.s[i])return;
        b.M.val[end]=-reg;
        b.r[i]=-adjoint(p,i,b.l,a.box.z+n,p.c[i]);
    }else{
        b.M.val[end]=reg;
        for(int t=b.M.row[i];t<end;t++){
            double s=v.s[b.M.col[t]];
            b.M.val[t]=(s?s:1.)*p.A.values[b.ref[t].x];
        }
        b.r[i]=p.AL[i-n]-dot(p.A,i-n,a.box.x);
    }
}
__global__ void along(Model p,Resources a,KKT b,Support v){
    int j=int(idx());if(j>=a.k)return;
    double d=0.,e=0.,f=0.;
    int r=a.box.n+j;
    for(int t=b.M.row[r];t+1<b.M.row[r+1];++t){
        int i=b.M.col[t];
        double u=v.price[i],w=v.s[i]*adjoint(p,i,b.l,b.step+a.n,0.);
        d=fma(u,u,d);e=fma(u,w,e);f=fma(w,w,f);
    }
    v.poly[j]=make_double3(d,e,f);
}
// On the affine price subspace this is a monotone directional derivative.
// Sample the entire segment with one reduction per trial.
__global__ void search(Resources a,KKT b,Support v,double *scale,int iter,double tol,bool trace){
    double d=0.,mean=0.,half=.5*v.path->mu;
    for(int i=a.n+threadIdx.x;i<a.box.n;i+=256)d-=b.step[i]*(b.r[i]/scale[i]);
    for(int i=threadIdx.x;i<a.k;i+=256)mean+=sqrt(v.poly[i].x);
    d=sum(d);mean=sum(mean)/a.k;
    double t=1.;
    if(iter&&d<0.)for(int k=0;k<16;k++){
        double e=0.;
        for(int i=threadIdx.x;i<a.k;i+=256){
            auto u=v.poly[i];
            double h=half+hypot(half,sqrt(fmax(0.,fma(t,fma(t,u.z,2.*u.y),u.x))));
            e+=fma(t,u.z,u.y)/h-u.y/a.cone[i].lambda;
        }
        if(d+sum(e)<=-.5*d)break;
        t*=.5;
    }
    if(threadIdx.x)return;
    auto &q=*v.path;
    q.stop=!(isfinite(d)&&isfinite(mean));
    q.step=t;q.check=q.mu<=10*tol;
    if(trace)printf("Support %d mu %.3g slope %.5g alpha %.3g scale %.3g\n",iter,q.mu,d,t,mean);
    if(iter==1)q.mu=fmax(.25*tol/a.k,fmin(q.mu,mean));
    if(iter&&t==1.&&fabs(d)<=.1*q.mu*a.k)
        q.mu=fmax(.25*tol/a.k,.2*q.mu);
}
__global__ void advance(Resources a,KKT b,Support v){
    int i=int(idx()),n=a.n;
    double t=v.path->step;
    if(i<n)a.box.x[i]=fma(t*(v.s[i]?v.s[i]:1.),b.step[i],a.box.x[i]);
    if(i>=n&&i<a.box.n)a.box.z[i]=fma(t,b.step[i],a.box.z[i]);
    if(i<a.k){
        double &h=a.cone[i].lambda;
        h=fmax(0.,fma(t,b.step[a.box.n+i],h));
    }
}
#include "../../kernels/jordan.cuh"
inline bool support(Work &w,Model p,Point warm,Point out,double tol,
                    const char *&phase,std::function<bool()> &accept){
    int n=int(p.Q.ncol),l=int(p.A.nrow-p.qc.cone_dim),k=int(p.qc.count);
    if(p.Q.nnz||!k||p.qc.linear.nnz||!l||!p.qc.disjoint_quadratic_support)return false;
    System s{};s.n=n;s.m=l+k;s.l=l;s.k=k;
    Resources a(w,s,l,true);
    Path first{1.,0.,0,0};
    Support v{w.vec(n,true),a.inv,w.mem.alloc<double3>(k),w.mem.upload(&first,1)};
    int G=blocks(std::max(k,n+l)),J=blocks(k);
    axes<<<G,256>>>(p,a,v,warm,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad))return false;
    conic::Factor solver;
    KKT b=symbolic(w,p,solver);
    auto scale=w.vec(b.M.n);
    for(int i=0;i<96&&w.live();++i){
        ihpr_time::Span iteration_time(ihpr_time::Newton);
        support_rows<<<J,256>>>(p,a,b,v);
        affine_rows<<<G,256>>>(p,a,b,v);
        linear_solve(w,b,n,scale,solver,false);
        along<<<J,256>>>(p,a,b,v);
        search<<<1,256>>>(a,b,v,scale,i,tol,w.trace);
        advance<<<G,256>>>(a,b,v);
        w.ops.kernel_launches+=5;
        ++w.ops.trials;++w.ops.steps;++w.ops.corrections;
        if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
        if(read_control(&v.path->stop))return false;
        if(i==1&&w.live()){
            phase="HPR_then_ball_Newton";
            if(jordan(w,p,s,a,b,v,scale,solver,out,accept))return true;
        }
        if(!read_control(&v.path->check))continue;
        phase="HPR_then_support_Newton";
        if(publish(w,p,s,a,out,accept)){w.ops.corrected=1;return true;}
    }
    return false;
}
}
