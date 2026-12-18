#pragma once
#include "../hpr/loop.cuh"
#include "../linear/dense.cuh"
#include "../corrections/nt.cuh"

namespace conic {
#include "../dispatch/predictor.inc"
}
namespace conic::hpr {
// Positive weights on free variables and the free duals of equality rows.
// The bound-lifted QP starts from a tighter, unbalanced chart.
struct Parameters {
    double free_x=1e-4,free_y=1e-8,exponent=.75,limit=1e4;
    int length=3;
    bool conic=true;
    static Parameters qp(){return {1e-10,1e-10,1.,1e6,2,false};}
    Parameters alternate()const{
        Parameters next;
        if(conic)std::swap(next.free_x,next.free_y);
        else {next.length=2;next.conic=false;}
        return next;
    }
};
__device__ double direction(double t,double eps,Parameters opt){
    double b=fabs(t)/eps*.5;
    double v=fmin(opt.limit,pow(hypot(1.,b)+b,opt.exponent));
    return t>0?1/v:v;
}
__global__ void unit_change(Power *res,const Power *size,double *ratio,Parameters opt){
    double v=*ratio;
    if(opt.conic&&size->primal>0.&&size->dual>0.){
        double t=size->dual/size->primal;
        v=sqrt(v*fmin(v*16.,fmax(v/16.,t)));
        *ratio=fmin(1e6,fmax(1e-6,v));
    }
    double a=sqrt(*ratio);
    res->primal=hypot(a*res->primal,res->dual/a);
}
template<bool tile> __global__ void frame(Model p,State s,Metric h,Parameters opt,const Power *energy,
                      const double *ratio,double *z,double *anchor,double *tmp){
    int k=tile?p.large[blockIdx.x]:tid();if(k>=p.ng)return;
    auto g=p.g[k];if(!tile&&g.size>tiled)return;
    Team<tile> team;
    int i=g.start;
    double eps=fmax(1e-14,energy->primal/sqrt(double(p.N)));
    double mult=i<p.n?*ratio:1./(*ratio);
    double unit=sqrt(mult);
    double t=unit*component(s.u,g,0)-component(s.v,g,0)/unit;
    if(g.kind<Lorentz){
        double d=mult*(g.kind==Zero?1.:g.kind==Free?(i<p.n?opt.free_x:opt.free_y):
                 sq(direction(g.kind==Negative?-t:t,eps,opt)));
        h.d[i]=d;
        anchor[i]=z[i]=g.kind==Free?s.u[i]:d<=1?s.u[i]-s.v[i]/d:d*s.u[i]-s.v[i];
        return;
    }else{
        double r=0;
        for(int j=1+team.lane;j<g.size;j+=team.stride)
            r+=sq(unit*component(s.u,g,j)-component(s.v,g,j)/unit);
        r=sqrt(team.sum(r));
        double lo=direction(t-r,eps,opt),hi=direction(t+r,eps,opt);
        double a=sqrt(hi/lo),c=r>0?.5*(a-1/a)/r:0;
        for(int j=team.lane;j<g.size;j+=team.stride){
            h.d[i+j]=lo*hi*mult;
            h.f[i+j]=j?c*(unit*component(s.u,g,j)-component(s.v,g,j)/unit):.5*(a+1/a);
        }
        team.finish(g,h.f);
    }
    team.transform(g,h,s.u,z,false);
    team.transform(g,h,s.v,tmp,true);
    for(int j=i+team.lane;j<i+g.size;j+=team.stride)anchor[j]=z[j]=z[j]-tmp[j];
}
__global__ void right(Model p,State s,double *rhs){
    int i=tid();if(i<p.N)rhs[i]=-p.sign(i)*s.r[i];
}
template<bool tile> __global__ void step(Model p,Metric h,State s,const double *du,double theta,double *z,
                                     const double *anchor,double *tmp){
    int k=tile?p.large[blockIdx.x]:tid();if(k>=p.ng)return;
    Group g=p.g[k];
    if(!tile&&g.size>tiled)return;
    Team<tile> team;
    int i=g.start;
    if(g.kind<Lorentz)
        tmp[i]=du[i]*(g.kind==Free?1.:fmax(1.,h.d[i]));
    else team.transform(g,h,du,tmp,false);
    for(int j=i+team.lane;j<i+g.size;j+=team.stride){
        z[j]+=fma(theta,anchor[j]-z[j],2*(1-theta)*tmp[j]);
    }
    if(g.kind<Lorentz){
        double d=h.d[i],a=z[i];
        double w=g.kind==Zero?0.:g.kind==Free?a:g.kind==Positive?fmax(a,0.):fmin(a,0.);
        if(g.kind==Free)d=1.;
        s.u[i]=w/fmax(1.,d);
        s.v[i]=(w-a)*fmin(1.,d);
        return;
    }
    team.sync();
    double a=component(z,g,0),b=component(h.f,g,0),r2=0.,t=0.;
    for(int j=1+team.lane;j<g.size;j+=team.stride){
        double v=component(z,g,j);r2+=sq(v);t+=component(h.f,g,j)*v;
    }
    r2=team.sum(r2);t=team.sum(t);
    Projection pos(a,r2),neg(-a,r2);
    double scale=sqrt(h.d[i]),inv=1./scale;
    auto u=s.u+i,v=s.v+i;
    if(!team.lane){
        u[0]=(b*pos.head-pos.tail*t)*inv;
        v[0]=(b*neg.head-neg.tail*t)*scale;
    }
    for(int j=1+team.lane;j<g.size;j+=team.stride){
        double w=component(z,g,j),f=component(h.f,g,j);
        u[j]=(pos.tail*w-f*(pos.head-pos.tail*t/(1+b)))*inv;
        v[j]=(f*(neg.head-neg.tail*t/(1+b))-neg.tail*w)*scale;
    }
    team.finish(g,s.u);team.finish(g,s.v);
}
__global__ void sum_point(int n,const double *u,const double *du,double *w){
    int i=tid();if(i<n)w[i]=u[i]+du[i];
}
__global__ void combine(int n,State s,State start,double *z,const double *anchor,double theta){
    int i=tid();if(i>=n)return;
    if(theta<0){
        start.u[i]=s.u[i];
        start.v[i]=s.v[i];
        return;
    }
    s.u[i]=fma(theta,start.u[i]-s.u[i],s.u[i]);
    s.v[i]=fma(theta,start.v[i]-s.v[i],s.v[i]);
    z[i]=fma(theta,anchor[i]-z[i],z[i]);
}
template<class System,class Verify,class Layout> void scaled(const Data& a,const Layout& indices,Model p,Options opts,Report& report,
                                               Clock::time_point start,Verify& verify,Parameters params={},bool refine=false,
                                               bool recession=false){
    Pool mem;System line;
    auto vector=[&](){return mem.alloc<double>(p.N,true);};
    Metric h{vector(),vector()};
    State s{vector(),vector(),vector()};
    bool shadow=params.conic;
    State origin{};
    if(shadow)origin={vector(),vector(),nullptr};
    double *z=vector(),*anchor=vector(),*tmp=vector();
    Energy energy(p,mem),size(p,mem);
    auto ratio=mem.alloc<double>(1);
    unit<<<1,1>>>(1,ratio);
    report.route="hpr_metric";
    line.setup(a,indices,mem,report);
    // After the last solve the physical RHS is free until the next epoch or correction.
    State w{line.rhs,nullptr,nullptr};
    report.workspace=mem.bytes;
    auto t=Clock::now();
    int G=blocks(p.ng),N=blocks(p.N);
    double best=INFINITY;
    int stall=0;
    int wait=0;
    bool second=false,pivot=false;
    ihpr_console::observe("HPR",0);
    residual(p,s);
    for(;;){
        ihpr_time::Span epoch(ihpr_time::HPR,0,true);
        int n=std::min(params.length,opts.maxiter-report.iter);
        if(auto c=ihpr_console::active; c&&report.iter&&!c->suspended)
            c->restart(report.iter-report.corrections,"metric epoch");
        energy(p,{nullptr,s.r,nullptr});
        if(shadow)size(p,s);
        unit_change<<<1,1>>>(energy.out,size.out,ratio,params);
        frame<false><<<G,B>>>(p,s,h,params,energy.out,ratio,z,anchor,tmp);
        if(p.tiles)frame<true><<<p.tiles,B>>>(p,s,h,params,energy.out,ratio,z,anchor,tmp);
        if(shadow)combine<<<N,B>>>(p.N,s,origin,z,anchor,-1.);
        line.factor(p,h,report);
        // An intermediate residual is used only as the next signed RHS.
        bool fuse=shadow&&!p.compensate;
        for(int k=0;k<n;++k){
            if(!fuse||!k)right<<<N,B>>>(p,s,line.rhs);
            line.solve(report);
            double mass=params.length==2?1.:.5;
            double theta=mass/(k+1.+mass);
            if(shadow&&k+1==n)sum_point<<<N,B>>>(p.N,s.u,line.out,w.u);
            step<false><<<G,B>>>(p,h,s,line.out,shadow?0.:theta,z,anchor,tmp);
            if(p.tiles)step<true><<<p.tiles,B>>>(p,h,s,line.out,shadow?0.:theta,z,anchor,tmp);
            if(shadow)combine<<<N,B>>>(p.N,s,origin,z,anchor,theta);
            residual(p,s,{nullptr,nullptr,fuse&&k+1<n?line.rhs:nullptr});
            ++report.iter;
            ++epoch.total.calls;
        }
        epoch.end();
        // Only the QP continuation ignores physical scores when constructing
        // steps. Keep the equilibrated residual, all checks near convergence,
        // and a full original check before any restart or exit.
        if(wait>0&&report.iter<opts.maxiter&&(second||report.iter<256)&&elapsed(start)<opts.seconds){
            --wait;
            continue;
        }
        auto r=report.check=verify(shadow?w:s);
        if(shadow&&!r.bad&&r.score<=opts.tol)report.route="hpr_affine_shadow";
        if(shadow&&report.factors%8==0&&(r.bad||r.score>opts.tol)){
            r=report.check=verify(s);
        }
        ihpr_console::observe("HPR",report.iter-report.corrections,ihpr_console::values(r));
        if(opts.verbose&&(report.factors<=32||!(report.factors&(report.factors-1))||r.score<=opts.tol)){
            auto c=read_control(energy.out);
            if(ihpr_console::debug())fprintf(stderr,"metric %d %d %.5g %.5g %.5g %.5g %.5g %.5g %.6g\n",report.iter,report.factors,
                    c.primal,r.rp,r.rd,r.rc,r.rg,r.score,elapsed(t));
        }
        if(r.bad)break;
        if(elapsed(start)>=opts.seconds){report.status="TIME_LIMIT";break;}
        if(!r.blocked&&r.score<=opts.tol){report.status="OPTIMAL";break;}
        if(report.iter>=opts.maxiter){report.status="MAX_ITER";break;}
        // At the single QP restart, a failed early correction can
        // retry from the current HPR state on a purely scalar lift.
        bool early=report.iter==2*params.length&&(!shadow||r.score>sqrt(opts.tol));
        bool retry=!shadow&&!second&&p.compensate&&p.ng==p.N&&report.iter>=256;
        if(pivot&&report.iter-report.corrections<256)continue;
        if(refine&&(early||retry)&&(shadow?(recession||bounded_predictor(a,!p.wide&&!p.tiles)):!p.tiles)){
            ihpr_time::route(pivot?"pivoted_correction":retry?"proximal_correction":"cone_correction");
            try{
                if(pivot){
                    Pool scratch;
                    Unmerged full(scratch,p.N);
                    report.workspace+=scratch.bytes;
                    if(nt::correct(p,full,s,report,opts,start,verify,true)){
                        report.route="HPR_then_pivoted_Newton";
                        break;
                    }
                }else if(nt::correct(p,line,s,report,opts,start,verify,retry))break;
            }catch(const std::exception& e){
                cuda_ok(cudaDeviceSynchronize());
                if(opts.verbose&&ihpr_console::verbose())fprintf(stderr,"HPR correction declined: %s\n",e.what());
            }
            // Publish the HPR state even if the trial exhausted the cap.
            report.check=verify(s);
            ihpr_console::change("correction declined, resume HPR");
            ihpr_console::observe("HPR",report.iter-report.corrections,ihpr_console::values(report.check));
            if(report.iter>=opts.maxiter){report.status="MAX_ITER";break;}
            if(elapsed(start)>=opts.seconds){report.status="TIME_LIMIT";break;}
            // One alternative solve only after an unsuccessful sparse
            // retry. Bound the FP64 matrix itself to 512 MiB.
            if(retry&&!pivot&&size_t(p.N)*p.N<=(1u<<26)){pivot=true;continue;}
            pivot=false;
        }
        if(!shadow&&refine&&report.corrections){
            double v=report.check.score;
            wait=!std::isfinite(v)?0:v>64*opts.tol?7:v>4*opts.tol?1:0;
            if(!second&&report.iter>=256)wait=0;
        }
        // A reciprocal change of orientation swaps free-axis shifts.
        // For QP, damp both the axial and transverse cone eigenvalues.
        // The next epoch rebuilds the anchor in the new metric. Keep the
        // primal-dual iterate at an early plateau, cold-start on failure.
        bool exploded=shadow&&r.score>0x1p26*std::max(1.,best);
        int outer=report.iter-report.corrections;
        bool plateau=shadow&&!p.wide&&!p.tiles&&outer>=128&&stall>=19&&r.score>=.75*best;
        if(!second&&(report.iter>=(shadow?4096:256)||exploded||plateau)){
            if(plateau&&ihpr_console::debug())fprintf(stderr,"HPR orientation at %d, score %.6g\n",outer,r.score);
            second=true;
            params=params.alternate();
            if(auto c=ihpr_console::active; c&&c->detailed())
                c->note(ihpr_console::Text("  Change orientation   Iter %d",outer));
            best=INFINITY;
            stall=0;
            if(plateau&&!exploded)continue;
            cuda_ok(cudaMemsetAsync(s.u,0,p.N*sizeof(double)));
            cuda_ok(cudaMemsetAsync(s.v,0,p.N*sizeof(double)));
            unit<<<1,1>>>(1,ratio);
            residual(p,s);
        }else if(shadow){
            if(exploded)break;
            if(r.score<.75*best){best=r.score;stall=0;}
            else if(++stall>=20){
                params.length=5-params.length;
                stall=0;
                best=r.score;
            }
        }
    }
    report.solve=elapsed(t);
}
}
