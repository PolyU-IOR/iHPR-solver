#pragma once
#include "../../common/ihpr_work.hpp"
#include "../state/model.cuh"
namespace conic::hpr {
constexpr int short_limit=4;
constexpr int period=32;
struct Control {double sigma=1, initial=0, last=0; int base=0;};
struct Iterates {
    double *u,*anchor,*d,*ref,*scratch;
    State point;
    Control *control;
    __device__ double step(int i,int n)const{
        double s=control->sigma;
        return i<n?d[i]*s:d[i]/s;
    }
    template<bool check>
    __device__ void advance(int i,double a,double w,double step,double theta)const{
        double r=2*w-u[i];
        ref[i]=r;
        u[i]=fma(theta,anchor[i]-r,r);
        if(check){
            point.u[i]=w;
            point.v[i]=(w-a)/step;
            point.r[i]=w-r;
        }
    }
};
#include "../scaling/metric.inc.cu"
#include "../kernels/sweep.inc.cu"
#include "restart.inc.cu"
struct Slice {
    int first,count,nlong;
    int *large;
    Slice(const Data& a,Pool& mem,bool x){
        std::vector<int> list;
        first=-1;count=0;
        for(int k=0;k<int(a.groups.size());++k)if((a.groups[k].start<a.n)==x){
            if(first<0)first=k;
            ++count;
            if(a.groups[k].size>short_limit)list.push_back(k);
        }
        nlong=int(list.size());large=copy(mem,list);
    }
    template<bool x,bool check>
    void launch(Model p,Iterates s,int k,cudaStream_t stream){
        if(count)sweep<x,check><<<p.grid(count),B,0,stream>>>(p,s,first,count,k);
        if(nlong)long_sweep<x,check><<<nlong,B,0,stream>>>(p,s,large,k);
    }
};
#include "../../gpu/graphs/capture.inc.cu"
template<class Verify> void solve(const Data& a,Model p,Options opts,Report& report,Clock::time_point start,Verify& verify){
    auto t=Clock::now();
    Pool mem; Capture graph;
    auto vector=[&](){return mem.alloc<double>(p.N,true);};
    Iterates s{vector(),vector(),vector(),vector(),vector(),{vector(),vector(),vector()},mem.alloc<Control>(1)};
    auto tmp=mem.alloc<Motion>(blocks(p.N));
    Control c{};
    cuda_ok(cudaMemcpy(s.control,&c,sizeof(c),cudaMemcpyHostToDevice));
    Slice x(a,mem,true),y(a,mem,false);
    metric<<<p.grid(p.ng),B>>>(p,s.d);
    auto segment=[&](cudaStream_t stream,int n){
        for(int k=0;k<n-1;++k){
            x.launch<true,false>(p,s,k,stream);
            y.launch<false,false>(p,s,k,stream);
        }
        x.launch<true,true>(p,s,n-1,stream);
        y.launch<false,true>(p,s,n-1,stream);
    };
    report.route="hpr";
    ihpr_console::observe("HPR",0);
    for(;;){
        int n=std::min(period,opts.maxiter-report.iter);
        ihpr_time::Span epoch(ihpr_time::HPR,0,true);
        if(n==period&&report.iter>=2*period)
            graph.run([&](cudaStream_t stream){segment(stream,period);});
        else segment(nullptr,n);
        report.iter+=n;
        epoch.total.calls+=n;
        epoch.end();
        auto r=report.check=verify(s.point);
        ihpr_console::observe("HPR",report.iter,ihpr_console::values(r));
        if(opts.verbose&&(report.iter<=512||(report.iter&(report.iter-1))==0||r.score<=opts.tol)){
            c=read_control(s.control);
            if(ihpr_console::debug())fprintf(stderr,"hpr %d %d %.5g %.5g %.5g %.5g %.5g %.5g %.6g\n",report.iter,c.base+n,
                    c.sigma,r.rp,r.rd,r.rc,r.rg,r.score,elapsed(t));
        }
        if(r.bad)break;
        if(elapsed(start)>=opts.seconds){report.status="TIME_LIMIT";break;}
        if(r.score<=opts.tol){report.status="OPTIMAL";break;}
        if(report.iter>=opts.maxiter){report.status="MAX_ITER";break;}
        movement<<<blocks(p.N),B>>>(p,s,tmp);
        adapt<<<1,B>>>(s.control,tmp,blocks(p.N),report.iter);
        restart<<<blocks(p.N),B>>>(p.N,s);
        if(auto log=ihpr_console::active)log->device_restart=true;
    }
    report.solve=elapsed(t);
}
}
