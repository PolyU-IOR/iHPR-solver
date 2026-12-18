#pragma once
// Interior direction for the current HPR product of bounded cones.
// Reuse the metric and symbolic system owned by the outer HPR solve.
namespace conic::nt {
struct Work {
    Metric h;
    double *target,*dv,*l,*a,*b;
    int *bad;
    double reg=0.;
};
struct Change {
    double p,d,mu,pu,du,mix;
    int count,bad;
    __device__ Change operator()(Change a,Change b)const{
        return {fmin(a.p,b.p),fmin(a.d,b.d),a.mu+b.mu,a.pu+b.pu,a.du+b.du,
                a.mix+b.mix,a.count+b.count,a.bad|b.bad};
    }
};
__device__ double id(Group g,int j){
    return g.kind==Rotated?(j<2?hroot:0.):double(!j);
}
__device__ double rev(Group g,const double *x,int j){
    if(g.kind==Rotated&&j<2)return x[g.start+1-j];
    return j?-x[g.start+j]:x[g.start];
}
__device__ double dot(Group g,const double *x,const double *y){
    double t=0;
    for(int i=g.start;i<g.start+g.size;i++)t=fma(x[i],y[i],t);
    return t;
}
__device__ double det(Group g,const double *x){
    double tail=0;
    for(int j=1;j<g.size;j++)tail+=sq(component(x,g,j));
    double head=component(x,g,0),r=sqrt(tail);
    return (head-r)*(head+r);
}
__global__ void lift(Model p,State s,State from,double shift){
    int k=tid();if(k>=p.ng)return;
    auto g=p.g[k];
    for(int j=0;j<g.size;++j){
        int i=g.start+j;
        double e=g.kind>=Lorentz?id(g,j):g.kind==Positive?1.:g.kind==Negative?-1.:0.;
        s.u[i]=fma(e,shift,from.u[i]);s.v[i]=fma(e,shift,from.v[i]);
    }
}
// W = sqrt(t) [ f0 f'; f I+ff'/(1+f0) ] in Lorentz coordinates.
// Inversion interchanges the scale and changes the sign of the boost.
__device__ void root(Group g,Metric h,const double *x,double *y,bool inverse){
    double a=component(x,g,0),b=component(h.f,g,0),scale=sqrt(h.d[g.start]);
    double r=0,sign=inverse?-1.:1.;
    if(inverse)scale=1/scale;
    for(int j=1;j<g.size;j++)r+=component(x,g,j)*component(h.f,g,j);
    y[g.start]=(a*b+sign*r)*scale;
    for(int j=1;j<g.size;j++)
        y[g.start+j]=(component(x,g,j)+component(h.f,g,j)*(sign*a+r/(1+b)))*scale;
}
__device__ void central(Group g,State s,Work w,const double *du,double center){
    int k=g.start;
    // The scratch vectors use standard Lorentz coordinates, even for QR.
    root(g,w.h,s.u,w.l,false);
    root(g,w.h,du,w.a,false);
    root(g,w.h,w.dv,w.b,true);
    double r=center-dot(g,w.a,w.b);
    double d=w.l[k]*w.l[k],num=w.l[k]*r;
    for(int j=k+1;j<k+g.size;j++){
        double z=-w.a[k]*w.b[j]-w.b[k]*w.a[j];
        w.a[j]=z;num-=w.l[j]*z;d-=sq(w.l[j]);
    }
    w.a[k]=num/d;
    for(int j=k+1;j<k+g.size;j++)w.a[j]=(w.a[j]-w.a[k]*w.l[j])/w.l[k];
    rotate(w.a,g);
    root(g,w.h,w.a,w.b,false);
    rotate(w.b,g);
    for(int i=k;i<k+g.size;i++)w.target[i]=w.b[i]-s.v[i];
}
template<bool correct>
__global__ void right(Model p,State s,Work w,const Step *step,const double *du,double *rhs){
    int b=tid();if(b>=p.ng)return;
    auto g=p.g[b];int i=g.start;
    if(g.kind<Positive){
        w.h.d[i]=g.kind==Zero?1.:(w.reg?w.reg:1e-9);
        w.target[i]=0;rhs[i]=g.kind==Free?-p.sign(i)*s.r[i]:0.;
        return;
    }
    if(!correct){
        if(g.kind<Lorentz){
            w.h.d[i]=s.v[i]/s.u[i]+w.reg;
            w.target[i]=-s.v[i];
        }else{
            double a=sqrt(det(g,s.u)),d=sqrt(det(g,s.v));
            double f=rsqrt(2*(1+dot(g,s.u,s.v)/(a*d)));
            for(int j=0;j<g.size;j++){
                w.h.f[i+j]=f*(s.v[i+j]/d+rev(g,s.u,j)/a);
                w.h.d[i+j]=d/a;
                w.target[i+j]=-s.v[i+j];
            }
        }
    }else if(g.kind<Lorentz){
        w.target[i]=(step->center-du[i]*w.dv[i])/s.u[i]-s.v[i];
    }else central(g,s,w,du,step->center);
    if(!(w.h.d[i]>0.)||!isfinite(w.h.d[i]))atomicExch(w.bad,1);
    for(int j=i;j<i+g.size;j++){
        rhs[j]=p.sign(j)*(w.target[j]-s.r[j]);
        if(!isfinite(rhs[j]))atomicExch(w.bad,1);
    }
}
__device__ double boundary(Group g,const double *x,const double *dx){
    int k=g.start;
    if(g.kind<Lorentz)return x[k]*dx[k]<0?-x[k]/dx[k]:2.;
    double a=det(g,x),b=0,c=det(g,dx);
    if(!(a>0.)||!(component(x,g,0)>0.))return 0.;
    for(int j=0;j<g.size;j++)b+=rev(g,x,j)*dx[k+j];
    double r=sqrt(fmax(0.,b*b-a*c))-b;
    return r>0?a/r:2.;
}
__global__ void direction(Model p,State s,Work w,const double *du,Change *parts){
    Change z{2.,2.,0,0,0,0,0,0};
    if(tid()<p.ng){
        Group g=p.g[tid()];int i=g.start;
        if(g.kind<Positive){w.dv[i]=0.;z.bad|=!isfinite(du[i]);}
        else{
            double ft=g.kind>=Lorentz?dot(g,w.h.f,du):0;
            for(int j=0;j<g.size;j++){
                // The proximal diagonal belongs only to the KKT solve.
                double d=w.reg?s.v[i+j]/s.u[i+j]:w.h.d[i+j];
                w.dv[i+j]=w.target[i+j]-d*(g.kind<Lorentz?du[i+j]:2.*w.h.f[i+j]*ft-rev(g,du,j));
                z.bad|=!isfinite(du[i+j])||!isfinite(w.dv[i+j]);
            }
            bool x=i<p.n;
            double a=boundary(g,s.u,du),b=boundary(g,s.v,w.dv);
            z.p=x?a:b;z.d=x?b:a;
            z.mu=dot(g,s.u,s.v);z.mix=dot(g,du,w.dv);
            double c=dot(g,s.u,w.dv),d=dot(g,s.v,du);
            z.pu=x?d:c;z.du=x?c:d;
            z.count=1;
        }
    }
    z=conic::reduce(z);
    if(!threadIdx.x)parts[blockIdx.x]=z;
}
__global__ void fraction(const Change *parts,int count,Step *step,bool correct,int *bad){
    Change z{2.,2.,0,0,0,0,0,0};
    for(int i=threadIdx.x;i<count;i+=B)z=z(z,parts[i]);
    z=conic::reduce(z);
    if(threadIdx.x)return;
    double rate=correct?.99:1.;
    double a=fmin(1.,rate*z.p),b=fmin(1.,rate*z.d),center=0;
    if(z.count&&!correct){
        double ratio=(z.mu+a*z.pu+b*z.du+a*b*z.mix)/z.mu;
        ratio=fmin(1.,fmax(0.,ratio));
        center=ratio*ratio*ratio*z.mu/z.count;
    }
    if(z.bad||!(a>0&&b>0)||!isfinite(center))*bad=1;
    *step={a,b,center};
}
__global__ void move_point(Model p,State s,Work w,const double *du,const Step *step){
    int i=tid();if(i>=p.N||*w.bad)return;
    if(p.g[p.group[i]].kind==Zero)return;
    s.u[i]=fma(i<p.n?step->primal:step->dual,du[i],s.u[i]);
    s.v[i]=fma(i<p.n?step->dual:step->primal,w.dv[i],s.v[i]);
}

// The scalar lift has no Lorentz scratch use. Refine in the full
// system, including both sides of each merged interval. Reuse its factors.
__global__ void refinement(Model p,Metric h,double *rhs,const double *du,double *saved){
    int i=tid();if(i>=p.N)return;
    saved[i]=du[i];
    double t=fma(-p.sign(i)*h.d[i],du[i],rhs[i]);
    for(int k=p.ptr[i];k<p.ptr[i+1];++k)t=fma(-p.val[k],du[p.col[k]],t);
    rhs[i]=t;
}
__global__ void accumulate(int n,double *du,const double *saved){
    int i=tid();if(i<n)du[i]+=saved[i];
}

// A normalized gap can stay near one while infeasibility is decreasing.
// This test can extend an interior trial. It cannot certify a point.
__global__ void progress(Model p,State s,State from,double *previous,bool first,int *stop,bool proximal){
    Power z{};
    for(int i=threadIdx.x;i<p.N;i+=B){
        z.primal=fma(s.r[i],s.r[i],z.primal);
        z.dual=fma(from.r[i],from.r[i],z.dual);
        if(proximal)z.primal+=sq(s.u[i]*s.v[i]);
    }
    z=conic::reduce(z);
    if(!threadIdx.x){
        double base=first?z.dual:*previous;
        *stop=proximal?!(isfinite(z.primal)&&(first||z.primal<.9*base)):
                         !(z.primal<.25*base&&isfinite(base));
        *previous=z.primal;
    }
}
template<class System,class Verify>
bool correct(Model p,System& line,State from,Report& report,Options opts,Clock::time_point start,Verify& verify,bool proximal=false){
    Pool mem;
    auto vec=[&](){return mem.alloc<double>(p.N);};
    State s{vec(),vec(),vec()};
    Work w{{vec(),vec()},vec(),vec(),vec(),vec(),vec(),mem.alloc<int>(1,true)};
    auto step=mem.alloc<Step>(1);
    int G=blocks(p.ng);
    auto parts=mem.alloc<Change>(G);
    auto previous=mem.alloc<double>(1);
    report.workspace+=mem.bytes;
    double shift=proximal?std::min(.125,1./std::sqrt(double(p.N))):.125;
    lift<<<G,B>>>(p,s,from,shift);
    int age=0;bool first=true;
    double best=INFINITY;
    for(int k=0;k<(proximal?96:p.tiles?80:36)&&report.iter<opts.maxiter&&elapsed(start)<opts.seconds;++k){
        ihpr_time::Span iteration_time(ihpr_time::Interior,0);
        ++ihpr_time::work.newton_trials;
        ihpr_console::Attempt attempt;
        if(proximal)w.reg=std::max(1e-11,std::ldexp(1e-4,-k));
        if(auto c=ihpr_console::active;c&&c->detailed()&&!c->suspended&&proximal)
            c->note(ihpr_console::Text("  Newton regularization %.4g",w.reg));
        residual(p,s);
        right<false><<<G,B>>>(p,s,w,step,line.out,line.rhs);
        if(gd::read_control(w.bad))break;
        line.factor(p,w.h,report);
        for(int pass=0;pass<2;++pass){
            if(pass)right<true><<<G,B>>>(p,s,w,step,line.out,line.rhs);
            line.solve(report);
            if(proximal){
                refinement<<<G,B>>>(p,w.h,line.rhs,line.out,w.b);
                line.solve(report);
                accumulate<<<G,B>>>(p.N,line.out,w.b);
            }
            direction<<<G,B>>>(p,s,w,line.out,parts);
            fraction<<<1,B>>>(parts,G,step,bool(pass),w.bad);
            ++report.trials;
        }
        move_point<<<blocks(p.N),B>>>(p,s,w,line.out,step);
        if(gd::read_control(w.bad))break;
        ++report.iter;++report.corrections;
        ++iteration_time.total.calls;
        iteration_time.end();
        auto r=verify(s);
        ihpr_console::observe("Newton",report.corrections,ihpr_console::values(r));
        attempt.accepted=!r.bad&&!r.blocked&&r.score<=opts.tol;
        if(opts.verbose){
            auto a=gd::read_control(step);
            attempt.p=a.primal;attempt.d=a.dual;
            if(ihpr_console::debug())fprintf(stderr,"Cone normal %d %.3g %.3g merit %.6g\n",k+1,a.primal,a.dual,r.score);
        }
        if(r.bad||!std::isfinite(r.score))break;
        if(!r.blocked&&r.score<=opts.tol){
            report.check=r;report.status="OPTIMAL";
            report.route=proximal?"HPR_then_proximal_Newton":"HPR_then_cone_Newton";
            return true;
        }
        if(r.score<.95*best){best=r.score;age=0;}
        else if(++age>=(proximal?16:10)){
            residual(p,s);
            progress<<<1,B>>>(p,s,from,previous,first,w.bad,proximal);
            if(gd::read_control(w.bad))break;
            first=false;age=0;
        }
    }
    return false;
}
}
