// GPU acceptance on the original (unscaled) coordinates. FP64 error-free
// products and two-component sums limit cancellation in objective and gap.
#include "certificate.cuh"
#include <cmath>
namespace gd {
namespace {
constexpr int T=128;
struct Acc {
    double h,l;
    __device__ void add(double a){
        const double s=__dadd_rn(h,a);
        const double v=__dsub_rn(s,h);
        double e=__dadd_rn(__dsub_rn(h,__dsub_rn(s,v)),__dsub_rn(a,v));
        e=__dadd_rn(e,l);
        const double t=__dadd_rn(s,e);
        l=__dsub_rn(e,__dsub_rn(t,s));h=t;
    }
    __device__ void product(double a,double b){
        double q=__dmul_rn(a,b);
        add(q);add(__fma_rn(a,b,-q));
    }
    __device__ void merge(Acc a,double scale=1.){
        product(a.h,scale);product(a.l,scale);
    }
    __device__ double get()const{return __dadd_rn(h,l);}
};
__device__ Acc row(Mat a,size_t i,const double *x){
    Acc r{};
    for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];++j)r.product(a.values[j],x[a.col_ind[j]]);
    return r;
}
// Every lane, including the inactive tail of the last block, participates.
// Use the original two-component sum on short rows. A warp works together
// only on a row with enough terms to amortize the reduction.
__device__ Acc cooperative(Mat a,size_t i,const double *x){
    constexpr unsigned mask=0xffffffff;
    int lane=threadIdx.x&31;
    int b=i<a.nrow?int(a.row_ptr[i]):0,e=i<a.nrow?int(a.row_ptr[i+1]):0;
    bool long_row=e-b>=512;
    unsigned tasks=__ballot_sync(mask,long_row);
    Acc value{};
    if(i<a.nrow&&!long_row)value=row(a,i,x);
    for(;tasks;tasks&=tasks-1){
        int src=__ffs(tasks)-1;
        size_t first=__shfl_sync(mask,b,src),last=__shfl_sync(mask,e,src);
        Acc t{};
        for(size_t j=first+lane;j<last;j+=32)t.product(a.values[j],x[a.col_ind[j]]);
        for(int step=16;step;step/=2){
            double h=__shfl_down_sync(mask,t.h,step),l=__shfl_down_sync(mask,t.l,step);
            if(lane<step){t.add(h);t.add(l);}
        }
        double h=__shfl_sync(mask,t.h,0),l=__shfl_sync(mask,t.l,0);
        if(lane==src)value={h,l};
    }
    return value;
}
__device__ void change(double &old,double replacement,double &delta,int *bad){
    if(!isfinite(old)||!isfinite(replacement))atomicExch(bad,1);
    else delta=fmax(delta,fabs(replacement-old));
    old=replacement;
}
#include "../postsolve/recover.inc.cu"
struct Record {
    Acc half,linear,interval,cone,curvature;
    double lp,lscale,cp,cscale,rd,ds,dd,dds,qc,comp,rk,rphi,recovery;
    int bad;
    __device__ void merge(const Record &b){
        half.merge(b.half);linear.merge(b.linear);interval.merge(b.interval);
        cone.merge(b.cone);curvature.merge(b.curvature);
#define MERGE(k) k=fmax(k,b.k)
        MERGE(lp);MERGE(lscale);MERGE(cp);MERGE(cscale);MERGE(rd);MERGE(ds);
        MERGE(dd);MERGE(dds);MERGE(qc);MERGE(comp);MERGE(rk);MERGE(rphi);MERGE(recovery);
#undef MERGE
        bad|=b.bad;
    }
    __device__ void support(double y,double l,double u){
        if(!y)return;
        double endpoint=y>0?l:u;
        if(!isfinite(endpoint))bad=1;
        else interval.product(-y,endpoint);
    }
};
__device__ void column(Record &r,Model p,Point a,const int *owner,size_t i,Acc q,Acc aty={}){
    const size_t linear=p.A.nrow-p.qc.cone_dim;
    Acc direct=aty;
    double x=a.x[i],z=a.z[i],c=p.c[i];
    if(p.qc.count)for(size_t j=p.AT.row_ptr[i];j<p.AT.row_ptr[i+1];++j){
        size_t k=p.AT.col_ind[j];
        double w=p.AT.values[j];
        aty.product(a.y[k],w);
        if(k<linear)direct.product(a.y[k],w);
        else{
            int t=owner[k-linear];
            size_t begin=p.row_cone_offsets[t];
            double mu=a.y[begin]+a.y[begin+1];
            if(k==begin)direct.product(mu,w); // lifted linear head is -C
            if(k>=begin+2){
                size_t d=p.qc.diagonal.row_ptr[t]+(k-begin-2);
                Acc gradient{};gradient.product(-p.qc.diagonal.values[d],x);
                direct.merge(gradient,mu);
            }
        }
    }
    r.half.merge(q,.5*x);r.linear.product(c,x);
    r.support(z,p.l[i],p.u[i]);
    r.ds=fmax(fabs(c),positive_max(q.get(),aty.get()));
    r.dds=fmax(fabs(c),positive_max(q.get(),direct.get()));
    aty.merge(q,-1);aty.add(-c);
    r.rphi=fabs(project(aty.get(),p.l[i]-x,p.u[i]-x));
    aty.add(z);r.rd=fabs(aty.get());
    direct.merge(q,-1);direct.add(z);direct.add(-c);r.dd=fabs(direct.get());
    r.bad|=!(isfinite(r.rd)&&isfinite(r.ds)&&
              x>=p.l[i]&&x<=p.u[i]);
}
__device__ void interval(Record &r,Model p,Point a,size_t i,double ax){
    double l=p.AL[i],u=p.AU[i],y=a.y[i];
    r.lp=fmax(0.,fmax(l-ax,ax-u));r.lscale=fabs(ax);
    if(isfinite(l))r.lscale=fmax(r.lscale,fabs(l));
    if(isfinite(u))r.lscale=fmax(r.lscale,fabs(u));
    r.rk=fabs(project(y,ax-u,ax-l));
    r.support(y,l,u);r.bad|=!isfinite(ax);
}
__device__ void cone(Record &r,Model p,Point a,size_t t){
    size_t b=p.row_cone_offsets[t],e=p.row_cone_offsets[t+1];
    r.bad|=a.y[b]<upper_tail(a.y,b,e);
    Acc tail{},delta{},shift_tail{};
    double head=0,shift_head=0;
    for(size_t k=b;k<e;++k){
        auto v=row(p.A,k,a.x);
        double rhs=p.soc_rhs[k],y=a.y[k];
        r.cscale=fmax(r.cscale,positive_max(rhs,v.get()));
        r.cone.product(-rhs,y);v.add(-rhs);
        double w=v.get(),shift=w-y;
        if(k==b){
            head=w;shift_head=shift;delta.product(-w,w);
        }else{
            tail.product(w,w);delta.product(w,w);shift_tail.product(shift,shift);
        }
    }
    double h=sqrt(tail.get());
    r.cp=h<=-head?-head:head<=0?.5*(h-head):fmax(0.,delta.get()/(2*(h+head)));
    // R_K for the translated cone. Compute the full vector in original units.
    double u=sqrt(shift_tail.get());
    const double s=u<=shift_head?1.:u<=-shift_head?0.:.5*(1+shift_head/u);
    double v=u<=shift_head?shift_head:u<=-shift_head?0.:.5*(shift_head+u);
    r.rk=fabs(head-v);
    for(size_t k=b+1;k<e;++k){
        double w=row(p.A,k,a.x).get()-p.soc_rhs[k];
        r.rk=fmax(r.rk,fabs(w-s*(w-a.y[k])));
    }
    auto &q=p.qc;
    double mu=a.y[b]+a.y[b+1];
    Acc half{};
    for(size_t j=q.diagonal.row_ptr[t];j<q.diagonal.row_ptr[t+1];++j){
        double x=a.x[q.diagonal.col_ind[j]];
        Acc square{};square.product(x,x);
        half.merge(square,.5*q.diagonal.values[j]);
    }
    auto err=row(q.linear,t,a.x);
    err.merge(half);
    double size=positive_max(err.get(),q.offset[t]);
    err.add(q.offset[t]);
    r.qc=fmax(0.,err.get())/(1+size);
    r.comp=mu>1.?fabs(err.get())/(1./mu+size):fabs(mu*err.get())/(1+fabs(mu)*size);
    r.curvature.product(mu,q.offset[t]);
    r.curvature.merge(half,-mu);
    r.bad|=!(isfinite(h)&&isfinite(r.cp)&&isfinite(r.cscale));
}
__device__ void reduce(Record r,Record *out){
    __shared__ Record work[T];
    const int t=threadIdx.x;
    work[t]=r;
    __syncthreads();
    for(int k=T/2;k;k>>=1){
        if(t<k)work[t].merge(work[t+k]);
        __syncthreads();
    }
    if(!t)out[blockIdx.x]=work[0];
}
__global__ void evaluate(Model p,Point a,const int *owner,const double *delta,Record *out,size_t count){
    size_t i=idx(),linear=p.A.nrow-p.qc.cone_dim;
    Record r{};
    if(!p.qc.count){
        auto q=cooperative(p.Q,i,a.x),y=cooperative(p.AT,i,a.y);
        auto u=cooperative(p.A,i,a.x);
        if(i<p.Q.ncol)column(r,p,a,owner,i,q,y);
        if(i<linear)interval(r,p,a,i,u.get());
    }else{
        if(i<p.Q.ncol)column(r,p,a,owner,i,row(p.Q,i,a.x));
        if(i<linear)interval(r,p,a,i,row(p.A,i,a.x).get());
        else if(i-linear<p.num_row_cones)cone(r,p,a,i-linear);
    }
    if(i<count)r.recovery=delta[i];
    reduce(r,out);
}
__global__ void collapse(const Record *in,Record *out,size_t n){
    Record r{};
    if(idx()<n)r=in[idx()];
    reduce(r,out);
}
__device__ CCCheck finish(const Record &r,double offset,bool direct){
    Acc P=r.half,D{};
    P.merge(r.linear);
    D.merge(r.half,-1);D.merge(r.interval,-1);
    if(direct)D.merge(r.curvature);
    else D.merge(r.cone,-1);
    Acc difference=P;difference.merge(D,-1.);
    CCCheck g{};
    g.primal=P.get();g.dual=D.get();
    P.add(offset);g.objective=P.get();
    g.eta_gap=fabs(difference.get())/(1+positive_max(g.primal,g.dual));
    g.eta_p=direct?r.lp/(1+r.lscale):fmax(r.lp,r.cp)/(1+fmax(r.lscale,r.cscale));
    g.eta_d=direct?r.dd/(1+r.dds):r.rd/(1+r.ds);
    g.eta_qc=direct?r.qc:0;g.eta_comp=direct?r.comp:0;
    g.stop=fmax(g.eta_gap,fmax(g.eta_p,g.eta_d));
    if(direct)g.stop=fmax(g.stop,fmax(g.eta_qc,g.eta_comp));
    return g;
}
__global__ void decide(const Record *a,double offset,double tol,const int *bad,Grade *grade){
    auto &r=*a;
    auto s=finish(r,offset,false);
    auto d=finish(r,offset,true);
    const bool valid=!*bad&&!r.bad&&isfinite(s.eta_gap)&&isfinite(s.eta_p)&&
        isfinite(s.eta_d)&&isfinite(s.primal)&&isfinite(s.dual)&&isfinite(s.objective);
    // Only the three relative errors on K determine convergence.
    *grade={s,d,r.recovery,r.rphi,r.rk,valid,valid&&s.stop<=tol};
    // Private transport only. These two fields have no lifted definition.
    // The unlifted (direct) metrics and the acceptance gate are unchanged.
    grade->lifted.eta_qc=fmax(r.lp,r.cp);
    grade->lifted.eta_comp=r.rd;
}
}
Monitor::Monitor(const Problem &m):problem(m){
    auto &p=m.p;
    items=std::max(p.Q.ncol,p.A.nrow-p.qc.cone_dim+p.num_row_cones);
    out=work.alloc<Grade>(1);
    first=work.alloc<Record>(blocks(items,T));
    second=work.alloc<Record>(blocks(blocks(items,T),T));
    change=work.alloc<double>(items);bad=work.alloc<int>(1);
}
bool Monitor::evaluate(Point a,double tol,Grade *snapshot){
    const auto &p=problem.p;
    cuda_ok(cudaMemsetAsync(bad,0,sizeof(int)));
    recover<<<blocks(items),256>>>(p,a,change,bad);
    size_t n=blocks(items,T);
    auto f=static_cast<Record*>(first),s=static_cast<Record*>(second);
    gd::evaluate<<<int(n),T>>>(p,a,problem.cone,change,f,items);
    while(n>1){
        int next=blocks(n,T);
        collapse<<<next,T>>>(f,s,n);std::swap(f,s);n=next;
    }
    decide<<<1,1>>>(f,p.obj_constant,tol,bad,out);
    cuda_ok(cudaGetLastError());
    ++calls;
    if(snapshot){*snapshot=read_control(out);return snapshot->accepted!=0;}
    return read_control(&out->accepted)!=0;
}
}
