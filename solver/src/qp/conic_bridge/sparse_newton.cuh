#pragma once
#include "../../conic/linear/direct.hpp"
namespace gd::reduced::flow {
// The correction has one dual coordinate per linear or quadratic row.
// Reuse each Hessian coefficient, merging overlapping gradient supports.
struct KKT {
    int l,*role;
    double *r,*step;
    conic::CSR M;
    int2 *ref;
};
template<class T> std::vector<T> host(const T *v,size_t n){
    std::vector<T> out(n);
    if(n)cuda_ok(cudaMemcpy(out.data(),v,n*sizeof(T),cudaMemcpyDeviceToHost));
    return out;
}
#include "../corrections/structured/quotient.cuh"
KKT symbolic(Work &w,Model p,conic::Factor& solver,cells::Groups *group=nullptr){
    int n=int(p.Q.ncol),k=int(p.qc.count),l=int(p.A.nrow-p.qc.cone_dim),m=n+l+k;
    std::vector<int> row{0},col;
    std::vector<int2> ref;
    row.reserve(m+1);col.reserve(m+p.A.nnz+p.Q.nnz);ref.reserve(col.capacity());
    auto put=[&](int j,int src=-1,int tail=-1){
        col.push_back(j);ref.push_back(make_int2(src,tail));
    };
    auto end=[&](int diag=-1){put(int(row.size())-1,diag);row.push_back(int(col.size()));};
    if(p.Q.nnz){
        auto r=host(p.Q.row_ptr,n+1),c=host(p.Q.col_ind,p.Q.nnz);
        for(int i=0;i<n;++i){
            int d=-1;
            for(int t=int(r[i]);t<int(r[i+1]);++t){
                if(int(c[t])==i)d=t;
                if(int(c[t])<i)put(int(c[t]),t);
            }
            end(d);
        }
    }else for(int i=0;i<n;++i)end();
    if(l){
        auto r=host(p.A.row_ptr,l+1),c=host(p.A.col_ind,r.back());
        for(int i=0;i<l;++i){
            for(int t=int(r[i]);t<int(r[i+1]);++t)put(int(c[t]),t);
            end();
        }
    }
    if(k){
        auto L=p.qc.linear,D=p.qc.diagonal;
        auto r=host(L.row_ptr,k+1),c=host(L.col_ind,L.nnz);
        auto s=host(D.row_ptr,k+1),d=host(D.col_ind,D.nnz);
        for(int j=0;j<k;++j){
            int u=int(r[j]),v=int(s[j]),U=int(r[j+1]),V=int(s[j+1]);
            while(u<U||v<V){
                int f=u==U?n:int(c[u]),g=v==V?n:int(d[v]);
                put(std::min(f,g),f<=g?u++:-1,g<=f?v++:-1);
            }
            end();
        }
    }
    for(int i=0;i<m;++i)
        for(int t=row[i]+1;t<row[i+1];++t)
            require(col[t]>col[t-1],"symbolic rows must have unique ordered entries");
    conic::CSR a{m,w.mem.upload(row.data(),row.size()),w.mem.upload(col.data(),col.size()),
                 w.vec(col.size(),true)};
    KKT b{l,w.mem.alloc<int>(p.qc.cone_dim),w.vec(m),w.vec(m),a,w.mem.upload(ref.data(),ref.size())};
    if(!group||!cells::build(w,p,b,row,col,solver,*group))
        solver.setup(n,row,col,a,b.step,b.r,w.mem,true);
    return b;
}
__global__ void setup_x(Model p,Resources a,Point warm){
    int j=int(idx());if(j>=a.n)return;
    auto b=a.box;
    auto d=position(p.Q,j,j);
    double q=d==SIZE_MAX?0.:p.Q.values[d],w=a.it.base[j]=q>0.?q:1.;
    b.lo[j]=p.l[j];b.hi[j]=p.u[j];
    double t=warm.x[j]-warm.z[j]/w;
    b.x[j]=project(t,b.lo[j],b.hi[j]);b.z[j]=w*(b.x[j]-t);
}
__device__ double nonlinear(Model p,int j,const double *x){
    auto d=p.qc.diagonal;
    double r=p.qc.offset[j]+dot(p.qc.linear,j,x);
    for(size_t t=d.row_ptr[j];t<d.row_ptr[j+1];++t){
        double v=x[d.col_ind[t]];
        r=fma(.5*d.values[t]*v,v,r);
    }
    return r;
}
__global__ void setup_row(Model p,Resources a,KKT b,Point warm){
    int i=int(idx());if(i>=b.l+a.k)return;
    bool qc=i>=b.l;
    int j=qc?i-b.l:i;
    Mat A=qc?p.qc.linear:p.A;
    double v=0.;
    for(size_t t=A.row_ptr[j];t<A.row_ptr[j+1];++t)
        v+=A.values[t]*A.values[t]/a.it.base[A.col_ind[t]];
    if(!qc){
        double u=a.it.base[a.n+i]=v>0.?1./v:1.;
        double r=dot(A,j,a.box.x)-warm.y[i]/u;
        int k=a.n+i;
        a.box.lo[k]=p.AL[i];a.box.hi[k]=p.AU[i];
        a.box.x[k]=project(r,p.AL[i],p.AU[i]);a.box.z[k]=u*(a.box.x[k]-r);
        return;
    }
    Mat D=p.qc.diagonal;
    int h=int(p.row_cone_offsets[j]),z=h-b.l;
    b.role[z]=j;b.role[z+1]=-1;
    for(size_t t=D.row_ptr[j];t<D.row_ptr[j+1];++t){
        double u=D.values[t]/sqrt(a.it.base[D.col_ind[t]]);
        v=fma(u,u,v);
        b.role[z+2+t-D.row_ptr[j]]=-2-j;
    }
    auto& c=a.cone[j];
    c.unit=v>0.?1./sqrt(v):1.;
    double t=(warm.y[h]+warm.y[h+1])/c.unit+c.unit*nonlinear(p,j,a.box.x);
    c.lambda=fmax(0.,t);c.slack=fmax(0.,-t);
}
// The unlifted gradient and Hessian diagonals include every QC incidence.
__global__ void residual(Model p,Resources a,KKT b){
    int i=int(idx());if(i>=b.M.n)return;
    int n=a.n,r=i-n;
    auto z=a.box.z;
    if(i<n){
        double d=dot(p.Q,i,a.box.x)+p.c[i]-z[i],curve=0.;
        for(size_t t=p.AT.row_ptr[i];t<p.AT.row_ptr[i+1];++t){
            int id=int(p.AT.col_ind[t]);
            if(id<b.l){d=fma(-p.AT.values[t],z[n+id],d);continue;}
            int f=b.role[id-b.l];if(f==-1)continue;
            int j=f>=0?f:-2-f;
            auto c=a.cone[j];
            double y=c.unit*c.lambda;
            if(f>=0)d=fma(-p.AT.values[t],y,d);
            else{
                size_t u=p.qc.diagonal.row_ptr[j]+id-p.row_cone_offsets[j]-2;
                double v=y*p.qc.diagonal.values[u];curve+=v;d=fma(v,a.box.x[i],d);
            }
        }
        a.inv[i]=curve;b.r[i]=d;
    }else if(r<b.l)b.r[i]=dot(p.A,r,a.box.x)-a.box.x[i];
    else{
        auto c=a.cone[r-b.l];
        b.r[i]=c.unit*nonlinear(p,r-b.l,a.box.x)+c.slack;
    }
}
__global__ void entries(Model p,Resources a,KKT b){
    int i=int(idx());auto M=b.M;
    if(i>=M.n)return;
    int t=M.row[i],end=M.row[i+1]-1;
    if(i<a.n){
        int q=b.ref[end].x;
        M.val[end]=-(a.it.d[i]+a.inv[i]+(q<0?0.:p.Q.values[q]));
        for(;t<end;++t)M.val[t]=-p.Q.values[b.ref[t].x];
    }else if(i<a.box.n){
        M.val[end]=1./a.it.d[i];
        for(;t<end;++t)M.val[t]=-p.A.values[b.ref[t].x];
    }else{
        int j=i-a.box.n;auto &c=a.cone[j];
        M.val[end]=1./c.rho;
        for(;t<end;++t){
            int2 v=b.ref[t];
            double g=v.x<0?0.:p.qc.linear.values[v.x];
            if(v.y>=0)g=fma(p.qc.diagonal.values[v.y],a.box.x[M.col[t]],g);
            M.val[t]=-c.unit*g;
        }
    }
}
// Congruence by the inverse square roots of the primal and
// approximate Schur diagonals. The nonlinear residuals do not change.
template<bool primal> __global__ void balance_kkt(conic::CSR M,int n,double *scale){
    int i=int(idx())+(primal?0:n);if(i>=(primal?n:M.n))return;
    int end=M.row[i+1]-1;
    double v=fabs(M.val[end]);
    if(!primal)for(int k=M.row[i];k<end;++k){
        double e=scale[M.col[k]]*M.val[k];v=fma(e,e,v);
    }
    scale[i]=1./sqrt(v);
}
__global__ void scale_kkt(conic::CSR M,double *scale,double *v,bool matrix){
    int i=int(idx());if(i>=M.n)return;
    v[i]*=scale[i];
    if(matrix)for(int k=M.row[i];k<M.row[i+1];++k)M.val[k]*=scale[i]*scale[M.col[k]];
}
__global__ void directions(Resources a,KKT b){
    int i=int(idx());
    if(i<a.n)a.it.r[i]=b.step[i];
    else if(i<a.box.n)a.it.r[i]=b.step[i]/a.it.d[i];
    else if(i<b.M.n){
        auto& c=a.cone[i-a.box.n];c.hat=b.step[i];
    }
}
// Joint primal and dual complementarity directions after an HPR prefix.
// A fixed coordinate has a free reaction. Absent sides contribute zero.
struct Pair { double sl,su,zl,zu; };
struct Watch { double best,mu,step,dual,avg,cross; int age,stop; };
struct Balance {
    Pair *s,*v;
    Watch *ctl;
    explicit Balance(Work &w,int n):s(w.mem.alloc<Pair>(n)),v(w.mem.alloc<Pair>(n)),
        ctl(w.mem.alloc<Watch>(1,true)){}
};
// Positive pair with difference d and product mu. Apply in
// reciprocal units without moving the HPR primal point.
__device__ double2 central_pair(double d,double root=.25){
    double mu=root*root;
    double v=.5*(fabs(d)+hypot(d,2*root));
    return d>=0.?make_double2(v,mu/v):make_double2(mu/v,v);
}

// Select the opening of a box pair in the units of the control energy.
__global__ void energy_scale(Resources a,Watch *ctl,const double *descent){
    double t=0.,gap=0.;
    for(int i=threadIdx.x;i<a.n;i+=256){
        t+=a.it.base[i];
        if(descent){
            auto b=a.box;
            double v=descent[i],d=v>0?b.hi[i]-b.x[i]:b.x[i]-b.lo[i];
            gap+=fabs(v)*(isfinite(d)?d:1.+fabs(b.x[i]));
        }
    }
    t=sum(t);if(descent)gap=sum(gap);
    if(!threadIdx.x)ctl->avg=descent?sqrt(fmax(.0625*t,.5*gap)/a.n):.25*sqrt(t/a.n);
}
__global__ void interior(Resources a,Balance h,bool feasible){
    double root=a.k?.25:h.ctl->avg;
    int i=int(idx());auto b=a.box;
    if(i<b.n){
        double x=b.x[i],z=b.z[i],l=b.lo[i],u=b.hi[i],w=sqrt(a.it.base[i]);
        Pair t{1.,1.,0.,0.};
        if(l<u){
            if(feasible){
                // Strictly feasible affine graph. Retain the physical slacks.
                if(isfinite(l)){t.sl=x-l;t.zl=root*root/t.sl;}
                if(isfinite(u)){t.su=u-x;t.zu=root*root/t.su;}
            }else{
                if(isfinite(l)){
                    double2 p=central_pair(w*(x-l)-fmax(z,0.)/w,root);
                    t.sl=p.x/w;t.zl=p.y*w;
                }
                if(isfinite(u)){
                    double2 p=central_pair(w*(u-x)-fmax(-z,0.)/w,root);
                    t.su=p.x/w;t.zu=p.y*w;
                }
            }
            b.z[i]=t.zl-t.zu;
        }
        h.s[i]=t;
    }
    if(i<a.k){
        auto &c=a.cone[i];
        double2 p=central_pair(c.lambda-c.slack);
        c.lambda=p.x;c.slack=p.y;
    }
}
__global__ void potential(Resources a,Balance h,const double *r,int iter,bool trace){
    double g=0.,n=0.,f=0.;
    for(int i=threadIdx.x;i<a.box.n+a.k;i+=256){
        double v=r[i],w=1.;
        if(i<a.box.n){
            double l=a.box.lo[i],u=a.box.hi[i];
            auto t=h.s[i];
            if(l<u){
                if(isfinite(l)){
                    double e=a.box.x[i]-l-t.sl;
                    f=fma(a.it.base[i]*e,e,f);g=fma(t.sl,t.zl,g);++n;
                }
                if(isfinite(u)){
                    double e=u-a.box.x[i]-t.su;
                    f=fma(a.it.base[i]*e,e,f);g=fma(t.su,t.zu,g);++n;
                }
            }
            w=i<a.n?1./a.it.base[i]:a.it.base[i];
        }else{
            auto c=a.cone[i-a.box.n];
            g=fma(c.lambda,c.slack,g);++n;
        }
        f=fma(w*v,v,f);
    }
    f=sum(f);g=sum(g);n=sum(n);
    if(!threadIdx.x){
        auto &q=*h.ctl;
        double merit=f+g;
        if(!iter||merit<.95*q.best){q.best=merit;q.age=0;}
        else ++q.age;
        q.stop=!(merit>=0.&&isfinite(merit))||q.age>10;
        q.avg=g/fmax(n,1.);
        if(trace)printf("Normal alpha 0 merit %.8g mu %.8g step %.4g %.4g\n",merit,q.avg,q.step,q.dual);
        q.mu=q.cross=0.;q.step=q.dual=1.;
    }
}
__global__ void target(Balance h){
    auto &q=*h.ctl;
    double gap=1.-fmin(q.step,q.dual);
    q.mu=fmax(.015,fmin(.7,gap*gap*gap))*q.avg;
    q.cross=(1.-gap)*(1.-gap);
    q.step=q.dual=1.;
}
__global__ void cross_terms(Model p,Resources a,Balance h,bool volume,double *r){
    int i=int(idx());if(i>=a.k)return;
    auto c=a.cone[i];
    double alpha=fmin(h.ctl->step,h.ctl->dual);
    double y=c.unit*c.hat*alpha*alpha,q=0.;
    auto D=p.qc.diagonal;
    for(size_t t=D.row_ptr[i];t<D.row_ptr[i+1];++t){
        int j=volume?i:int(D.col_ind[t]);
        double x=a.it.r[j],v=x*D.values[t];
        if(volume)r[j]=fma(v,y,r[j]);else atomicAdd(r+j,v*y);
        q=fma(v,x,q);
    }
    r[a.box.n+i]+=0.5*q*c.unit*alpha*alpha;
}
__global__ void shift(Resources a,Balance h,double *r){
    int i=int(idx());double mu=h.ctl->mu,cross=h.ctl->cross;
    if(i<a.box.n){
        auto b=a.box;auto m=a.it;auto t=h.s[i];
        double l=b.lo[i],u=b.hi[i],w=m.base[i];
        double d=0.,gl=0.,gu=0.;Pair v{};if(cross)v=h.v[i];
        if(l==u)d=1e10*w;
        else{
            if(isfinite(l)){d+=t.zl/t.sl;gl=(mu-cross*v.sl*v.zl-t.zl*(b.x[i]-l))/t.sl;}
            if(isfinite(u)){d+=t.zu/t.su;gu=(mu-cross*v.su*v.zu-t.zu*(u-b.x[i]))/t.su;}
        }
        m.e[i]=gl;m.b[i]=gu;double g=gl-gu;
        m.d[i]=d=fmax(1e-10*w,d);m.a[i]=g;
        r[i]-=i<a.n?g:g/d;
    }
    if(i<a.k){
        auto &c=a.cone[i];
        c.rho=c.lambda/c.slack;
        c.beta=(mu-(cross?cross*c.beta*c.hat:0.))/c.lambda-c.slack;
        r[a.box.n+i]+=c.beta;
    }
}
__device__ double length(double u,double v){
    if(!isfinite(v)||!(u>0))return 0.;
    return v<0.?fmin(1.,-.995*u/v):1.;
}
__global__ void tangent(Resources a,Balance h){
    int i=int(idx());double alpha=1.,dual=1.;
    if(i<a.box.n){
        auto m=a.it;auto t=h.s[i];auto b=a.box;
        double l=b.lo[i],u=b.hi[i],x=m.r[i];
        if(i>=a.n)x+=m.a[i]/m.d[i];
        m.r[i]=x;
        Pair v{};
        if(l==u){m.r[i]=0.;v.zl=-m.d[i]*x;}
        else{
            if(isfinite(l)){
                v.zl=m.e[i]-t.zl*x/t.sl;
                v.sl=(b.x[i]-l-t.sl)+x;
                alpha=length(t.sl,v.sl);dual=length(t.zl,v.zl);
            }
            if(isfinite(u)){
                v.zu=m.b[i]+t.zu*x/t.su;
                v.su=(u-b.x[i]-t.su)-x;
                alpha=fmin(alpha,length(t.su,v.su));dual=fmin(dual,length(t.zu,v.zu));
            }
        }
        h.v[i]=v;
    }
    if(i<a.k){
        auto &c=a.cone[i];c.beta-=c.hat/c.rho;
        alpha=fmin(alpha,length(c.slack,c.beta));dual=fmin(dual,length(c.lambda,c.hat));
    }
    if(dual<1.)atomicMin(reinterpret_cast<unsigned long long*>(&h.ctl->dual),__double_as_longlong(dual));
    if(alpha<1.)atomicMin(reinterpret_cast<unsigned long long*>(&h.ctl->step),__double_as_longlong(alpha));
}
__global__ void move(Resources a,Balance h,bool feasible){
    int i=int(idx());double t=fmin(h.ctl->step,h.ctl->dual),u=t;
    if(feasible){t=h.ctl->step;u=h.ctl->dual;}
    if(i<a.box.n){
        auto b=a.box;auto v=h.v[i];auto &s=h.s[i];
        if(b.lo[i]==b.hi[i])b.z[i]=fma(u,v.zl,b.z[i]);
        else{
            b.x[i]=fma(t,a.it.r[i],b.x[i]);
            s.sl=fma(t,v.sl,s.sl);s.su=fma(t,v.su,s.su);
            s.zl=fma(u,v.zl,s.zl);s.zu=fma(u,v.zu,s.zu);
            b.z[i]=s.zl-s.zu;
        }
    }
    if(i<a.k){
        auto &c=a.cone[i];
        c.lambda=fma(u,c.hat,c.lambda);
        c.slack=fma(t,c.beta,c.slack);
    }
}
template<class Evaluate,class Solve,class Recover>
bool correct(Work &w,Model p,Resources a,bool volume,double *r,Evaluate eval,Solve solve,Recover recover,const double *descent=nullptr){
    const bool feasible=descent;
    int R=blocks(std::max(a.box.n,a.k));
    Balance h(w,a.box.n);
    if(!a.k){energy_scale<<<1,256>>>(a,h.ctl,descent);++w.ops.kernel_launches;}
    interior<<<R,256>>>(a,h,feasible);++w.ops.kernel_launches;
    for(int i=0;i<56&&w.live();++i){
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        eval();
        potential<<<1,256>>>(a,h,r,i,w.trace);++w.ops.kernel_launches;
        if(read_control(&h.ctl->stop))return false;
        for(int pass=0;pass<2;++pass){
            if(pass){
                eval();
                if(a.k){
                    cross_terms<<<blocks(a.k),256>>>(p,a,h,volume,r);
                    ++w.ops.kernel_launches;
                }
                target<<<1,1>>>(h);++w.ops.kernel_launches;
            }
            shift<<<R,256>>>(a,h,r);
            solve(bool(pass));
            tangent<<<R,256>>>(a,h);
            w.ops.kernel_launches+=2;++w.ops.trials;
        }
        move<<<R,256>>>(a,h,feasible);
        ++w.ops.kernel_launches;++w.ops.steps;++w.ops.corrections;
        if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
        if(recover(i,h.ctl)){w.ops.corrected=1;return true;}
    }
    return false;
}
inline void linear_solve(Work &w,KKT b,int n,double *scale,conic::Factor &solver,bool reuse){
    int G=blocks(b.M.n);
    if(!reuse){
        balance_kkt<true><<<blocks(n),256>>>(b.M,n,scale);
        balance_kkt<false><<<blocks(b.M.n-n),256>>>(b.M,n,scale);
        w.ops.kernel_launches+=2;
    }
    scale_kkt<<<G,256>>>(b.M,scale,b.r,!reuse);
    if(!reuse){solver.factor();++w.ops.factors;}
    solver.solve();
    scale_kkt<<<G,256>>>(b.M,scale,b.step,false);
    w.ops.kernel_launches+=2;
    ++w.ops.solves;
}
inline bool publish(Work &w,Model p,System s,Resources a,Point out,std::function<bool()> &accept){
    int n=a.n;
    cuda_ok(cudaMemcpyAsync(out.x,a.box.x,n*sizeof(double),cudaMemcpyDeviceToDevice));
    cuda_ok(cudaMemcpyAsync(out.z,a.box.z,n*sizeof(double),cudaMemcpyDeviceToDevice));
    lift<<<blocks(s.m),256>>>(p,s,a,out,w.bad);
    ++w.ops.kernel_launches;
    w.check();
    return accept();
}
bool improve(Work &w,Model p,Point warm,Point out,std::function<bool()> &accept,
             const char *&phase,cells::Groups *group=nullptr){
    conic::Factor solver;
    KKT b=symbolic(w,p,solver,group);
    phase=group&&group->id?"HPR_then_quotient_Newton":"HPR_then_sparse_Newton";
    int l=b.l,k=int(p.qc.count),n=int(p.Q.ncol),m=l+k;
    System s{};s.n=n;s.m=m;s.l=l;s.k=k;
    Resources a(w,s,l,true);
    int G=blocks(b.M.n);
    auto scale=w.vec(b.M.n);
    setup_x<<<blocks(n),256>>>(p,a,warm);
    setup_row<<<blocks(m),256>>>(p,a,b,warm);
    w.ops.kernel_launches+=2;
    return correct(w,p,a,false,b.r,[&](){
        residual<<<G,256>>>(p,a,b);++w.ops.kernel_launches;
    },[&](bool reuse){
        if(!reuse){entries<<<G,256>>>(p,a,b);++w.ops.kernel_launches;}
        if(group&&group->id){
            auto g=*group;
            cuda_ok(cudaMemsetAsync(g.q.r,0,g.q.M.n*sizeof(double)));
            if(!reuse)cuda_ok(cudaMemsetAsync(g.q.M.val,0,g.nz*sizeof(double)));
            cells::assemble<<<G,256>>>(b,g,!reuse);
            linear_solve(w,g.q,g.n,scale,solver,reuse);
            cuda_ok(cudaMemsetAsync(g.error,0,b.M.n*sizeof(double)));
            cells::lift<<<G,256>>>(b,g);
            cells::check<<<G,256>>>(b,g,w.bad);
            w.ops.kernel_launches+=3;
            require(!read_control(w.bad),"full KKT residual outside quotient");
        }else linear_solve(w,b,n,scale,solver,reuse);
        directions<<<G,256>>>(a,b);
        ++w.ops.kernel_launches;
    },[&](int,Watch*){
        return publish(w,p,s,a,out,accept);
    });
}
}
#include "../corrections/structured/boundary.cuh"
#include "../corrections/structured/support.cuh"
#include "../corrections/structured/spline.cuh"
#include "../corrections/structured/epigraph.cuh"
#include "../kernels/projection.cuh"
#include "../corrections/structured/ball.cuh"
namespace gd {
bool normal_sparse(const Model& p,Point warm,Point out,double seconds,int steps,
                   CCDeviceStats &ops,double tol,bool polar,const char *&phase,
                   std::function<bool()> accept){
    reduced::Work w(ops,steps+int(ops.steps),seconds);
    if(!p.qc.count){
        if(p.A.nrow==p.Q.ncol){
            phase="HPR_then_l1_SSN";
            if(reduced::l1::fit(w,p,warm,out,tol,accept))return true;
            if(!w.live()||p.A.nnz+2!=3*p.Q.ncol)return false;
            cuda_ok(cudaMemsetAsync(w.bad,0,sizeof(int)));
        }
        if(4*p.A.nrow<=p.Q.ncol){
            phase="HPR_then_box_SSN";
            return reduced::projection::fit(w,p,warm,out,tol,accept);
        }
        phase="HPR_then_spline_normal";
        return reduced::flow::spline::fit(w,p,warm,out,tol,accept);
    }
    if(affine_ball(p)){
        phase="HPR_then_ellipsoid_Newton";
        return reduced::ball::fit(w,p,warm,out,accept);
    }
    if(polar)return reduced::flow::support(w,p,warm,out,tol,phase,accept);
    reduced::elliptic::Lattice grid{};
    if(reduced::elliptic::recognize(w,p,grid)){
        phase="HPR_then_boundary_Newton";
        return reduced::elliptic::boundary(w,p,warm,out,grid,accept);
    }
    cuda_ok(cudaMemsetAsync(w.bad,0,sizeof(int)));
    if(p.Q.nnz&&p.Q.nnz<=p.Q.ncol&&p.qc.linear.nnz>=p.qc.count&&
       p.A.nrow>p.qc.cone_dim){
        reduced::flow::cells::Groups group{};
        try{
            reduced::Work trial(ops,w.limit,.5*seconds);
            if(reduced::flow::improve(trial,p,warm,out,accept,phase,&group))return true;
        }catch(const std::exception& e){
            cuda_ok(cudaDeviceSynchronize());
            if(w.trace)fprintf(stderr,"Partition declined: %s\n",e.what());
        }
        if(!group.id||!w.live())return false;
    }
    return reduced::flow::improve(w,p,warm,out,accept,phase);
}
}
