#include <cstdlib>
#include <cstring>
#include <omp.h>
#include "qp.cuh"
#include "../../conic/scaling/scaling.cuh"
#include "../../conic/linear/schur.cuh"

#include "../../conic/corrections/nt_batch.inc.cu"
namespace conic {
namespace {
// All coefficients remain on device. The symbolic analysis only needs
// the bound types, cone offsets and nonzero locations.
template<class T> std::vector<T> indices(const T *p,size_t n){
    std::vector<T> v(n);
    if(n)cuda_ok(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
}
__global__ void sides(gd::Model q,int count,int *kind){
    int i=tid();if(i>=count)return;
    int j=i-int(q.Q.ncol);
    double l=j<0?q.l[i]:q.AL[j],u=j<0?q.u[i]:q.AU[j];
    kind[i]=l==u?4:int(isfinite(l))+2*int(isfinite(u));
}
__device__ double entry(gd::Model q,int k){
    return k==INT_MAX?1.:k<0?-q.Q.values[-1-k]:q.A.values[k];
}
__global__ void coefficients(gd::Model q,Model p,const int *side,const int *src){
    int j=tid();
    if(j<p.n)p.q[j]=q.c[j];
    else if(j<p.N){
        int ref=side[j-p.n],i=ref<0?-ref-1:ref,k=i-p.n;
        if(k<0)p.q[j]=-(ref<0?q.u[i]:q.l[i]);
        else if(k<int(q.A.nrow-q.qc.cone_dim))p.q[j]=-(ref<0?q.AU[k]:q.AL[k]);
        else p.q[j]=-q.soc_rhs[k];
    }
    if(j<p.ptr[p.N])p.val[j]=entry(q,src[j]);
}
__global__ void original_point(Model p,State s,const int2 *map,gd::Point point,int count){
    int i=tid();if(i>=count)return;
    int2 r=map[i];
    double y=r.x>=0?s.u[r.x]*p.us[r.x]:0.;
    if(r.y>=0)y+=s.u[r.y]*p.us[r.y];
    if(i<p.n){point.x[i]=s.u[i]*p.us[i];point.z[i]=y;}
    else point.y[i-p.n]=y;
}
struct Lifting {
    Data a;
    std::vector<int> side,src;
    std::vector<int2> map;
    explicit Lifting(const gd::Model& q,Pool& mem){
        need(!q.num_var_cones&&q.Q.ncol+q.A.nrow<INT_MAX/4&&
             q.Q.nnz+2*q.A.nnz+2*q.Q.ncol<INT_MAX/2,"QP symbolic capacity");
        int n=a.n=int(q.Q.ncol),linear=int(q.A.nrow-q.qc.cone_dim);
        a.quadratic=q.Q.nnz>0;
        map.assign(n+q.A.nrow,make_int2(-1,-1));
        auto type=mem.alloc<int>(n+linear);
        sides<<<blocks(n+linear),B>>>(q,n+linear,type);
        auto kind=indices(type,n+linear);
        auto row=indices(q.A.row_ptr,q.A.nrow?q.A.nrow+1:0),col=indices(q.A.col_ind,q.A.nnz);
        auto edge=[&](int i,int j,int ref){
            a.edges.emplace_back(i,j,0.);src.push_back(ref);
        };
        auto add=[&](int i,bool upper){
            int k=n+a.m++;
            side.push_back(upper?-i-1:i);
            if(i<n)edge(k,i,INT_MAX);
            else for(size_t t=row[i-n];t<row[i-n+1];++t)edge(k,int(col[t]),int(t));
            return k;
        };
        for(int i=0;i<n;++i)a.groups.push_back({i,1,Free});
        for(int i=0;i<n+linear;++i){
            if(kind[i]&5){
                int k=map[i].x=add(i,false);
                a.groups.push_back({k,1,kind[i]==4?Free:Positive});
            }
            if(kind[i]&2){
                int k=map[i].y=add(i,true);
                a.groups.push_back({k,1,Negative});
            }
        }
        if(q.num_row_cones){
            auto cone=indices(q.row_cone_offsets,q.num_row_cones+1);
            for(size_t j=0;j<q.num_row_cones;j++){
                a.groups.push_back({n+a.m,int(cone[j+1]-cone[j]),Lorentz});
                for(size_t i=cone[j];i<cone[j+1];i++)map[n+i].x=add(n+int(i),false);
            }
        }
        if(a.quadratic){
            auto ptr=indices(q.Q.row_ptr,n+1),index=indices(q.Q.col_ind,q.Q.nnz);
            for(int i=0;i<n;i++)for(size_t j=ptr[i];j<ptr[i+1];j++)
                if(int(index[j])<=i)edge(i,int(index[j]),-int(j)-1);
        }
        a.q.resize(a.size());
    }
};
}
}
namespace gd {
HPRQPStatus quadratic_metric(const Model& q,Point out,const Grade *quality,double tol,double seconds,int steps,
                           CCDeviceStats &stats,bool refine,std::function<bool()> accept){
    using namespace conic;
    auto start=Clock::now();
    Pool pool;
    Lifting lift(q,pool);
    Graph graph(lift.a,&lift.src);
    auto p=upload(lift.a,graph,pool,true);
    auto map=copy(pool,lift.map);
    int count=int(lift.map.size());
    auto src=copy(pool,graph.source);
    coefficients<<<blocks(std::max(size_t(p.N),graph.col.size())),B>>>(q,p,copy(pool,lift.side),src);
    equilibrate(p,pool);
    Options opts{tol,seconds,steps,std::getenv("CONIC_TRACE")!=nullptr};
    Report report;
    auto check=[&](State s){
        original_point<<<blocks(count),B>>>(p,s,map,out,count);
        Result r{};
        r.blocked=!accept();
        auto g=read_control(quality);
        const auto& s0=g.lifted;
        r.ap=s0.eta_qc;r.ad=s0.eta_comp;
        r.pobj=s0.objective;r.dobj=s0.dual+q.obj_constant;
        r.rp=s0.eta_p;r.rd=s0.eta_d;r.rg=s0.eta_gap;
        r.rc=g.direct.eta_comp;r.rk=g.direct.eta_qc;
        r.score=g.valid?s0.stop:INFINITY;
        return r;
    };
    auto account=[&](){
        stats.steps=report.iter;stats.factors=report.factors;stats.solves=report.solves;
        stats.device_bytes=pool.bytes+report.workspace;
        stats.corrections=report.corrections;stats.trials=report.trials;
        stats.corrected=!strcmp(report.route,"HPR_then_pivoted_Newton")?3:
                        !strcmp(report.route,"HPR_then_proximal_Newton")?2:
                        !strcmp(report.route,"HPR_then_cone_Newton");
    };
    try{hpr::scaled<qp::Reduced>(lift.a,qp::Layout{graph,lift.map},p,opts,report,start,check,hpr::Parameters::qp(),refine);}
    catch(...){account();throw;}
    account();
    if(!strcmp(report.status,"OPTIMAL"))return HPRQP_STATUS_OPTIMAL;
    if(!strcmp(report.status,"TIME_LIMIT"))return HPRQP_STATUS_TIME_LIMIT;
    if(!strcmp(report.status,"MAX_ITER"))return HPRQP_STATUS_MAX_ITER;
    return HPRQP_STATUS_CONTINUE;
}
}
