// GPU-only formulations. The profiler keeps separate operations, and the
// common interval-constrained scaled D1 path combines adjacent operations.
#include "maps.cuh"
#include "price.cuh"
#include <math_constants.h>
#include <cmath>
#include <cstdlib>

namespace gd::maps {
namespace {
constexpr int T=256;
#include "../kernels/map_products.inc.cu"
#include "../scaling/map_metric.inc.cu"
struct State {double *x,*w,*z,*y,*s;};
struct Buffers {
    double *at,*q,*diff,*arg,*ax,*row,*proj;
};
__global__ void dual_arg(Model p,State u,Buffers b,const Metric *h,bool d2){
    size_t j=idx();
    if(j<p.Q.ncol){
        double gradient=b.at[j]-b.q[j]-p.c[j]+(d2?u.z[j]:0.);
        b.arg[j]=fma(h->penalty(j),gradient,u.x[j]);
    }
}
__global__ void row_arg(size_t m,State u,Buffers b,const Metric *h,bool primal){
    size_t i=idx();
    if(i<m)b.row[i]=primal?fma(h->sigma,b.ax[i]-u.s[i],-u.y[i]):
                           fma(-h->curvature(i),u.y[i],b.ax[i]);
}
__global__ void dual_y(size_t m,State u,State bar,Buffers b,const Metric *h,bool forward){
    size_t i=idx();
    if(i<m){
        bar.y[i]=(b.proj[i]-b.row[i])/h->curvature(i);
        if(forward)b.proj[i]=bar.y[i]-u.y[i];
    }
}
__global__ void dual_mid(Model p,State u,State bar,Buffers b,const Metric *h,bool d2){
    size_t j=idx();
    if(j>=p.Q.ncol)return;
    if(d2)bar.x[j]=fma(h->sigma,b.at[j]-b.q[j]-p.c[j]+u.z[j],u.x[j]);
    else bar.z[j]=(bar.x[j]-b.arg[j])/h->penalty(j);
    double v=b.arg[j]=2*bar.x[j]-u.x[j];
    if(u.w){
        double dw=(v-u.w[j])*h->step(j);
        bar.w[j]=u.w[j]+dw;
        if(b.diff)b.diff[j]=dw;
    }
}
// Both sweeps use v - sigma Q (w_half - w). D1 projects on the row
// set next, D2 takes the box prox with its z shift.
__global__ void central_arg(size_t n,State u,Buffers b,const Metric *h,bool d2){
    size_t j=idx();
    if(j<n){
        double v=b.diff?fma(-h->penalty(j),b.q[j],b.arg[j]):b.arg[j];
        b.arg[j]=d2?fma(-h->gamma,u.z[j],v):v;
    }
}
__device__ void finish_w(State bar,const Metric *h,size_t j,double change){
    bar.w[j]=fma(h->penalty(j)*h->step(j),change,bar.w[j]);
}
__global__ void forward_y(size_t n,State bar,Buffers b,const Metric *h){
    size_t j=idx();
    if(j<n)finish_w(bar,h,j,b.at[j]);
}
__global__ void dual_z(size_t n,State u,State bar,Buffers b,const Metric *h){
    size_t j=idx();
    if(j<n){
        bar.z[j]=(bar.z[j]-b.arg[j])/h->gamma;
        if(b.diff)finish_w(bar,h,j,bar.z[j]-u.z[j]);
    }
}
__global__ void primal_arg(Model p,State u,Buffers b,const Metric *h){
    size_t j=idx();
    if(j<p.Q.ncol)b.arg[j]=u.x[j]-(b.at[j]+p.c[j]+b.q[j])/h->rho;
}
__global__ void primal_y(size_t m,State u,State bar,Buffers b,const Metric *h){
    size_t i=idx();
    if(i<m){
        double y=bar.y[i]=fma(-h->sigma,b.ax[i]-u.s[i],u.y[i]);
        b.row[i]=(fma(h->sigma,b.ax[i],-y)+h->eta*u.s[i])/h->gamma;
    }
}
__device__ void update(double *x,double *a,const double *bar,size_t i,double theta,bool restart,int *bad){
    double v=restart?bar[i]:fma(theta,a[i],(1-theta)*(2*bar[i]-x[i]));
    if(!isfinite(v))atomicExch(bad,1);
    x[i]=v;
    if(restart)a[i]=v;
}
// No operation following the x prox reads old x, and similarly for y.
// Every read of old w precedes the final transpose sweep.
struct Sweep {
    State u,a,v;
    Buffers b;
    Point out;
    const Metric *h;
    int *bad;
    int age;
    bool last;
    __device__ double weight()const{return 1./(age+2.);}
};
__device__ double row_dot(Mat p,size_t j,const double *v,int lanes){
    return !p.nnz?0.:lanes==32?warp_dot(p,j,v,false):dot(p,j,v);
}
// On a diagonal Q, keep r=w-LD A' y. Then A' y-Qw=L A' y-Qr
// and the row projection takes r_bar+LD A' y. No second A' multiply.
template<bool diagonal> __global__ void sweep_x(Model p,Sweep s,int lanes){
    size_t j=idx()/lanes;if(j>=p.Q.ncol)return;
    double t=row_dot(p.AT,j,s.u.y,lanes),q=row_dot(p.Q,j,s.u.w,lanes);
    if(lanes==32&&(threadIdx.x&31))return;
    if constexpr(diagonal)t*=s.h->step(j);
    double d=s.h->penalty(j),r=fma(d,t-q-p.c[j],s.u.x[j]);
    double x=s.v.x[j]=project(r,p.l[j],p.u[j]);
    if(s.last){
        s.out.x[j]=x;
        s.out.z[j]=s.v.z[j]=(x-r)/d;
    }
    double v=s.b.arg[j]=2*x-s.u.x[j];
    if constexpr(diagonal){
        double w=fma(d,t,s.u.w[j]);
        double a=s.h->step(j)*(v-w);
        s.v.w[j]=s.u.w[j]+a;
        s.b.arg[j]=fma(1.-s.h->step(j),w-v,v);
        update(s.u.w,s.a.w,s.v.w,j,s.weight(),s.last,s.bad);
    }else if(s.u.w){
        double dw=(v-s.u.w[j])*s.h->step(j);
        s.v.w[j]=s.u.w[j]+dw;
        if(s.b.diff)s.b.diff[j]=dw;
    }
    update(s.u.x,s.a.x,s.v.x,j,s.weight(),s.last,s.bad);
}
__global__ void sweep_center(Mat q,Sweep s,int lanes){
    size_t j=idx()/lanes;if(j>=q.nrow)return;
    double t=row_dot(q,j,s.b.diff,lanes);
    if(lanes==1||!(threadIdx.x&31))s.b.arg[j]=fma(-s.h->penalty(j),t,s.b.arg[j]);
}
__global__ void sweep_w(Mat at,Sweep s,int lanes){
    size_t j=idx()/lanes;if(j>=at.nrow)return;
    double t=row_dot(at,j,s.b.proj,lanes);
    if(lanes==32&&(threadIdx.x&31))return;
    if(at.nnz)finish_w(s.v,s.h,j,t);
    update(s.u.w,s.a.w,s.v.w,j,s.weight(),s.last,s.bad);
}
__global__ void advance(Model p,State u,State anchor,State bar,Buffers b,const Metric *h,
                        Point trial,int age,bool last,bool primal,int *bad){
    size_t i=idx();double w=1./(age+2.);
    if(i<p.Q.ncol){
        if(last){
            trial.x[i]=bar.x[i];
            trial.z[i]=primal?h->rho*(bar.x[i]-b.arg[i]):bar.z[i];
        }
        update(u.x,anchor.x,bar.x,i,w,last,bad);
        if(!primal){
            update(u.z,anchor.z,bar.z,i,w,last,bad);
            if(u.w)update(u.w,anchor.w,bar.w,i,w,last,bad);
        }
    }
    if(i<p.A.nrow){
        if(last)trial.y[i]=primal?h->gamma*(bar.s[i]-b.row[i]):bar.y[i];
        update(u.y,anchor.y,bar.y,i,w,last,bad);
        if(primal)update(u.s,anchor.s,bar.s,i,w,last,bad);
    }
}
__global__ void w_residual(Model p,State bar,Point trial,unsigned long long *out,const Metric *chart){
    size_t i=idx();
    double e=0,d=0;
    if(i<p.Q.ncol){
        double t=dot(p.AT,i,trial.y);
        double qw=dot(p.Q,i,bar.w);
        if(chart&&isolated(p.Q,i)){
            double w=fma(chart->penalty(i)*chart->step(i),t,bar.w[i]);
            qw=p.Q.values[p.Q.row_ptr[i]]*w;
        }
        e=fabs(qw-dot(p.Q,i,trial.x));
        d=fabs(t-qw+trial.z[i]-p.c[i]);
    }
    record_max(out,isfinite(e)?e:CUDART_INF);
    record_max(out+1,isfinite(d)?d:CUDART_INF);
}
struct Timers {
    CCOperationProfile &s;
    struct Event {
        cudaEvent_t start{},stop{};
        CCOperation op{};
        Event(){
            cuda_ok(cudaEventCreate(&start));
            auto status=cudaEventCreate(&stop);
            if(status!=cudaSuccess){cudaEventDestroy(start);cuda_ok(status);}
        }
        ~Event(){cudaEventDestroy(start);cudaEventDestroy(stop);}
    };
    std::vector<std::unique_ptr<Event>> pairs;
    size_t used=0;
    template<class Fn>void call(CCOperation op,Fn launch){
        ++s.calls[op];
        if(!s.timed){launch();return;}
        if(used==pairs.size())pairs.emplace_back(std::make_unique<Event>());
        auto &e=*pairs[used++];e.op=op;
        cuda_ok(cudaEventRecord(e.start));
        launch();
        cuda_ok(cudaEventRecord(e.stop));
    }
    void collect(){
        for(size_t i=0;i<used;i++){
            float ms=0;auto &e=*pairs[i];
            cuda_ok(cudaEventElapsedTime(&ms,e.start,e.stop));s.seconds[e.op]+=ms*.001;
        }
        used=0;
    }
};
} // namespace

struct Engine::Work {
    const Model &p;
    const CCMethod method;
    const bool primal,d2,sweep;
    const size_t n,m,both;
    const int col_grid,row_grid,proj_grid;
    int setup_launches=2;
    size_t counted=0;
    Pool memory;
    Timers timers;
    CCDeviceStats &stats;
    Metric *metric{};
    int *bad{};
    State u{},anchor{},bar{};
    Buffers b{};
    double *row_scale=nullptr;
    int layout=0;
    bool fused=false,diagonal=false;
    Work(const Model &model,CCMethod id,double sigma,CCDeviceStats &s,CCOperationProfile &op,bool profile)
      :p(model),method(id),primal(id==CC_MAP_P1),d2(id==CC_MAP_D2||id==CC_MAP_D2_SGS),
       sweep(id==CC_MAP_D2_SGS||id==CC_MAP_D1_SGS||id==CC_MAP_D1_BLOCK||id==CC_MAP_D1_SCALED),
       n(p.Q.ncol),m(p.A.nrow),both(std::max(n,m)),
       col_grid(blocks(n)),row_grid(blocks(m)),proj_grid(blocks(row_groups(p))),
       timers{op,{},0},stats(s){
        op.timed=int(profile);
        auto vec=[&](size_t k){return memory.alloc<double>(k,true);};
        auto state=[&](){return State{vec(n),vec(!primal&&p.Q.nnz?n:0),vec(!primal?n:0),vec(m),vec(primal?m:0)};};
        u=state();anchor=state();bar=state();
        b={vec(n),vec(n),vec(sweep&&u.w&&(d2||m)?n:0),vec(n),vec(m),vec(m),vec(!primal?m:0)};
        bad=memory.alloc<int>(2,true);
        metric=memory.alloc<Metric>(1);
        auto *high=memory.alloc<Maxima>(1,true);
        bool scaled=id==CC_MAP_D1_SCALED;
        fused=scaled&&!profile;
        auto block=vec((id==CC_MAP_D1_BLOCK||scaled)&&u.w?n:0);
        auto scale=vec(scaled?n:0),row=vec(scaled?m:0);
        // Reuse the A' buffer until the first product. It is zero when A=0.
        norm_bound<<<blocks(both),T>>>(p,high,block!=nullptr,sigma,scale,b.at,bad);
        weights<<<1,1>>>(high,method,sweep,sigma,block,scale,row,metric,bad);
        row_scale=row;
        if(row){
            row_bounds<<<proj_grid,T>>>(p,b.at,row,bad);
            ++setup_launches;
        }
        if(block){
            block_steps<<<col_grid,T>>>(p.Q,metric,bad);
            ++setup_launches;
        }
        cuda_ok(cudaGetLastError());
        stats.kernel_launches+=setup_launches;stats.device_bytes=std::max(stats.device_bytes,memory.bytes);
        require(!read_control(bad),"invalid scalar majorizer");
        if(fused)layout=read_control(bad+1);
        diagonal=fused&&u.w&&!(layout&1);
    }
    cudaStream_t stream{};
    cudaGraphExec_t epoch{};
    CCOperationProfile captured{};
    ~Work(){
        if(epoch)cudaGraphExecDestroy(epoch);
        if(stream)cudaStreamDestroy(stream);
    }
    int captured_steps=0;
    void replay(Point trial,int steps){
        if(epoch&&steps!=captured_steps){
            cuda_ok(cudaGraphExecDestroy(epoch));epoch=nullptr;
        }
        auto &ops=timers.s;
        if(!epoch){
            captured=ops;
            if(!stream)cuda_ok(cudaStreamCreate(&stream));
            cuda_ok(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            captured_steps=steps;launch(trial,steps);
            cudaGraph_t graph{};
            cuda_ok(cudaStreamEndCapture(stream,&graph));
            auto status=cudaGraphInstantiate(&epoch,graph,0);
            cudaGraphDestroy(graph);cuda_ok(status);
            for(int i=0;i<CC_OP_COUNT;++i)captured.calls[i]=ops.calls[i]-captured.calls[i];
        }else{
            for(int i=0;i<CC_OP_COUNT;++i)ops.calls[i]+=captured.calls[i];
            if(fused)count_sweeps(steps);
            else{
                stats.a_calls+=captured.calls[CC_OP_A];stats.at_calls+=captured.calls[CC_OP_AT];
                stats.q_calls+=captured.calls[CC_OP_Q];
                stats.projections+=captured.calls[CC_OP_PROX]+captured.calls[CC_OP_PROJECT];
            }
        }
        cuda_ok(cudaGraphLaunch(epoch,stream));
    }
    void apply(CCOperation op,Mat a,const double *x,double *y){
        // When A or Q vanishes, its dedicated zero-initialized buffer remains zero.
        if(!a.nnz)return;
        timers.call(op,[&](){
            if(a.nnz>32*a.nrow)
                wide_product<<<blocks(32*a.nrow),T,0,stream>>>(a,x,y);
            else product<<<blocks(a.nrow),T,0,stream>>>(a,x,y);
        });
        if(op==CC_OP_Q)++stats.q_calls;
        else if(op==CC_OP_A)++stats.a_calls;
        else ++stats.at_calls;
    }
    void box(const double *x,double *y){
        timers.call(CC_OP_PROX,[&](){prox<<<col_grid,T,0,stream>>>(p,x,y);});
        ++stats.projections;
    }
    void rows(double *out){
        timers.call(CC_OP_PROJECT,[&](){project_set<<<proj_grid,T,0,stream>>>(p,b.row,out);});
        ++stats.projections;
    }
    void price(bool forward){
        if(!m)return;
        apply(CC_OP_A,p.A,b.arg,b.ax);
        timers.call(CC_OP_UPDATE,[&](){row_arg<<<row_grid,T,0,stream>>>(m,u,b,metric,false);});
        rows(b.proj);
        timers.call(CC_OP_UPDATE,[&](){dual_y<<<row_grid,T,0,stream>>>(m,u,bar,b,metric,forward);});
    }
    void dual(){
        apply(CC_OP_AT,p.AT,u.y,b.at);
        apply(CC_OP_Q,p.Q,u.w,b.q);
        timers.call(CC_OP_UPDATE,[&](){dual_arg<<<col_grid,T,0,stream>>>(p,u,b,metric,d2);});
        if(d2){
            price(false);
            apply(CC_OP_AT,p.AT,bar.y,b.at);
        }else box(b.arg,bar.x);
        timers.call(CC_OP_UPDATE,[&](){dual_mid<<<col_grid,T,0,stream>>>(p,u,bar,b,metric,d2);});
        if(b.diff)
            apply(CC_OP_Q,p.Q,b.diff,b.q);
        if(d2||b.diff)
            timers.call(CC_OP_UPDATE,[&](){central_arg<<<col_grid,T,0,stream>>>(n,u,b,metric,d2);});
        if(d2){
            box(b.arg,bar.z);
            timers.call(CC_OP_UPDATE,[&](){dual_z<<<col_grid,T,0,stream>>>(n,u,bar,b,metric);});
        }else{
            price(b.diff!=nullptr);
            if(b.diff && p.A.nnz){
                apply(CC_OP_AT,p.AT,b.proj,b.at);
                timers.call(CC_OP_UPDATE,[&](){forward_y<<<col_grid,T,0,stream>>>(n,bar,b,metric);});
            }
        }
    }
    void slack(){
        if(m){
            apply(CC_OP_A,p.A,u.x,b.ax);
            timers.call(CC_OP_UPDATE,[&](){row_arg<<<row_grid,T,0,stream>>>(m,u,b,metric,true);});
            apply(CC_OP_AT,p.AT,b.row,b.at);
        }
        apply(CC_OP_Q,p.Q,u.x,b.q);
        timers.call(CC_OP_UPDATE,[&](){primal_arg<<<col_grid,T,0,stream>>>(p,u,b,metric);});
        box(b.arg,bar.x);
        if(m){
            apply(CC_OP_A,p.A,bar.x,b.ax);
            timers.call(CC_OP_UPDATE,[&](){primal_y<<<row_grid,T,0,stream>>>(m,u,bar,b,metric);});
            rows(bar.s);
        }
    }
    void count_sweeps(int steps){
        stats.q_calls+=steps*(int(u.w!=nullptr)+int(!diagonal&&b.diff));
        stats.at_calls+=steps*(p.A.nnz?1+int(!diagonal&&b.diff):0);
        stats.a_calls+=steps*int(p.A.nnz!=0);
        stats.projections+=steps*(1+int(m!=0));
    }
    void sweeps(Point trial,int steps){
        auto width=[&](Mat a,int flag){return (layout&flag)||a.nnz>32*a.nrow?32:1;};
        int aq=width(p.Q,8),at=width(p.AT,4),first=std::max(aq,at);
        price::Plan prices(p,layout&2);
        for(int j=0;j<steps;j++){
            Sweep s{u,anchor,bar,b,trial,metric,bad,j,j+1==steps};
            if(diagonal)sweep_x<true><<<blocks(n*first),T,0,stream>>>(p,s,first);
            else sweep_x<false><<<blocks(n*first),T,0,stream>>>(p,s,first);
            if(!diagonal&&b.diff)sweep_center<<<blocks(n*aq),T,0,stream>>>(p.Q,s,aq);
            if(m)prices(p,{b.arg,row_scale,nullptr,u.y,anchor.y,b.proj,
                            trial.y,bad,j,s.last},stream);
            if(!diagonal&&u.w)sweep_w<<<blocks(n*at),T,0,stream>>>(p.AT,s,at);
        }
        timers.s.calls[CC_OP_UPDATE]+=steps*(1+prices.launches()+int(!diagonal&&b.diff)+int(!diagonal&&u.w));
        count_sweeps(steps);
    }
    void launch(Point trial,int steps){
        if(fused){sweeps(trial,steps);return;}
        for(int j=0;j<steps;++j){
            if(primal)slack();else dual();
            timers.call(CC_OP_UPDATE,[&](){
                advance<<<blocks(both),T,0,stream>>>(p,u,anchor,bar,b,metric,trial,j,j+1==steps,primal,bad);
            });
        }
    }
    bool run(Point trial,int steps){
        require(steps>=1&&steps<=256,"invalid restart segment");
        if((steps==64||steps==256)&&stats.steps>=128&&!timers.s.timed)replay(trial,steps);
        else launch(trial,steps);
        cuda_ok(cudaGetLastError());
        bool ok=read_control(bad)==0;
        timers.collect();
        stats.steps+=steps;
        size_t total=0;
        for(auto count:timers.s.calls)total+=count;
        stats.kernel_launches+=total-counted;counted=total;
        return ok;
    }
};
Engine::Engine(const Model &p,CCMethod m,double sigma,CCDeviceStats &s,CCOperationProfile &profile,bool timed)
 :workspace(std::make_unique<Work>(p,m,sigma,s,profile,timed)){}
Engine::~Engine()=default;
const char *Engine::name()const{
    switch(workspace->method){
    case CC_MAP_D1:return "D1_range";
    case CC_MAP_D2:return "D2_range";
    case CC_MAP_P1:return "P1_slack";
    case CC_MAP_D2_SGS:return "D2_range_wzw";
    case CC_MAP_D1_SGS:return "D1_range_wyw";
    case CC_MAP_D1_BLOCK:return "D1_block_wyw";
    case CC_MAP_D1_SCALED:return "D1_scaled_wyw";
    default:return "unsupported";
    }
}
bool Engine::segment(Point trial,int steps){return workspace->run(trial,steps);}
void Engine::dual_diagnostics(Point trial,double *out)const{
    const auto &w=*workspace;
    require(!w.primal && out,"expected a dual method");
    Pool tmp;auto values=tmp.alloc<unsigned long long>(2,true);
    w_residual<<<w.col_grid,T>>>(w.p,w.bar,trial,values,w.diagonal?w.metric:nullptr);
    cuda_ok(cudaGetLastError());
    cuda_ok(cudaMemcpy(out,values,2*sizeof(double),cudaMemcpyDeviceToHost));
}

HPRQPStatus multiply(Mat a,const double *x,double *y){
    if((a.ncol&&!x)||(a.nrow&&!y)||(x&&x==y))return HPRQP_STATUS_INVALID_ARGUMENT;
    if(a.nrow)product<<<blocks(a.nrow),T>>>(a,x,y);
    return cudaGetLastError()==cudaSuccess?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
}
} // namespace gd::maps

#include "../../api/maps.inc.cu"
