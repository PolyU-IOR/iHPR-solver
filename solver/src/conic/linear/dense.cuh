#pragma once
#include "sparse.cuh"
#include <cublas_v2.h>
#include <cusolverDn.h>

namespace conic {
// Store the interface coupling as a column-major k by m matrix.
// Only exposed vertices of each component need a coupling column.
struct Split {
    int k,m,np,N,*pos,*order,*owner,*extid,*exposed,*aux,*info;
    Piece *piece;
    double *C,*E,*D,*inv;
    __device__ void set(int i,int j,double val,bool add=false)const{
        int u=pos[i],v=pos[j];
        double *p,*q=nullptr;
        if(u<k&&v<k){p=C+u*k+v;q=C+v*k+u;}
        else if(u>=k&&v>=k){
            auto a=piece[owner[i]];
            u-=a.first;v-=a.first;
            p=D+a.base+u*a.size+v;q=D+a.base+v*a.size+u;
        }else p=E+(u<k?extid[j]*k+u:extid[i]*k+v);
        if(add)atomicAdd(p,val);else *p=val;
        if(q&&p!=q){if(add)atomicAdd(q,val);else *q=val;}
    }
};
__global__ void fixed_entries(Model p,Split a){
    int i=blockIdx.x+p.n;
    if(p.g[p.group[i]].kind==Zero)return;
    for(int q=p.ptr[i]+threadIdx.x;q<p.ptr[i+1];q+=blockDim.x){
        int j=p.col[q];
        if(p.g[p.group[j]].kind!=Zero)a.set(i,j,p.val[q],true);
    }
}
__global__ void metric_blocks(Model p,Metric h,Split a){
    int i=tid();if(i>=p.N)return;
    int s=p.sign(i),idx=p.group[i];
    Group g=p.g[idx];
    for(int j=g.size<=clique?g.start:i;j<=i;j++)a.set(i,j,metric_entry(g,h,i,j,s));
    if(g.size<=clique)return;
    int t=a.aux[idx];
    double r=sqrt(2*h.d[i]);
    a.set(i,t,r*h.f[i]);
    if(i==g.start|| (i==g.start+1&&g.kind==Rotated))
        a.set(i,t+1,r*(g.kind==Rotated?hroot:1.));
    if(i==g.start){a.set(t,t,-s);a.set(t+1,t+1,s);}
}
// B is block diagonal. Pivot within every component independently.
__global__ void invert_blocks(Split a,double *work){
    int k=tid();if(k>=a.np)return;
    auto b=a.piece[k];
    double *x=work+b.base,*y=a.inv+b.base;
    int n=b.size;
    for(int j=0;j<n*n;++j){x[j]=a.D[b.base+j];y[j]=double(j%(n+1)==0);}
    for(int j=0;j<n;++j){
        int r=j;
        for(int i=j+1;i<n;i++)if(fabs(x[i*n+j])>fabs(x[r*n+j]))r=i;
        double d=x[r*n+j];
        if(d==0||!isfinite(d)){atomicExch(a.info,1);return;}
        for(int l=0;l<n;l++){
            double w=x[r*n+l],v=y[r*n+l];
            x[r*n+l]=x[j*n+l];y[r*n+l]=y[j*n+l];
            x[j*n+l]=w/d;y[j*n+l]=v/d;
        }
        for(int i=0;i<n;++i)if(i!=j){
            double t=x[i*n+j];
            for(int l=0;l<n;++l){
                x[i*n+l]-=t*x[j*n+l];
                y[i*n+l]-=t*y[j*n+l];
            }
        }
    }
}
__global__ void apply_inverse(Split a,double *F){
    int u=tid();if(u>=a.k*a.m)return;
    int col=u/a.k,orig=a.exposed[col];
    auto b=a.piece[a.owner[orig]];
    auto row=a.inv+b.base+(col-b.ext)*b.size;
    double t=0.;
    for(int j=0;j<b.count;++j)t=fma(row[j],a.E[(b.ext+j)*a.k+u%a.k],t);
    F[u]=t;
}
template<bool recover>
__global__ void substitute(Split a,const double *rhs,double *out,double *small,double *core){
    int i=tid();if(i>=a.N)return;
    int v=a.order[i];
    if(i<a.k){
        if(recover)out[v]=core[i];else core[i]=rhs[v];
        return;
    }
    int ext=a.extid[v];
    if(!recover&&ext<0)return;
    auto b=a.piece[a.owner[v]];
    auto row=a.inv+b.base+(i-b.first)*b.size;
    double t=0;
    for(int j=0;j<b.size;++j){
        double r=rhs[a.order[b.first+j]];
        if(recover&&j<b.count)r-=small[b.ext+j];
        t=fma(row[j],r,t);
    }
    if(recover)out[v]=t;else small[ext]=t;
}
inline void blas(cublasStatus_t status){need(status==CUBLAS_STATUS_SUCCESS,"cuBLAS error");}
inline void dn(cusolverStatus_t status){need(status==CUSOLVER_STATUS_SUCCESS,"cuSOLVER error");}
// cuBLAS stores the lower triangle in column-major order.
__global__ void mirror(double *a,int k){
    int u=tid();
    if(u<k*k&&u%k<u/k)a[u]=a[(u%k)*k+u/k];
}
struct PivotedLU {
    cusolverDnHandle_t solver=nullptr;
    double *schur,*lu;
    int *piv,*info;
    void allocate_lu(Pool& pool,int k){
        schur=pool.alloc<double>(size_t(k)*k);
        piv=pool.alloc<int>(k);info=pool.alloc<int>(1);
        dn(cusolverDnCreate(&solver));
        int size=0;dn(cusolverDnDgetrf_bufferSize(solver,k,k,schur,k,&size));
        lu=pool.alloc<double>(size);
    }
    void factor_lu(int k){
        dn(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDgetrf(solver,k,k,schur,k,lu,piv,info); }));
        need(!read_control(info),"singular dense factor");
    }
    void solve_lu(int k,double *v){
        dn(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDgetrs(solver,CUBLAS_OP_N,k,1,schur,k,piv,v,k,info); }));
        need(!read_control(info),"dense solve error");
    }
    ~PivotedLU(){if(solver)cusolverDnDestroy(solver);}
};
// For small stalled scalar lifts, retain every side of each interval.
// The diagonal congruence bounds the contribution of the barrier metric.
__device__ double weight(Metric h,int i){return rsqrt(fmax(1.,h.d[i]));}
__global__ void columns(Model p,Metric h,double *matrix){
    int i=tid();if(i>=p.N)return;
    double *v=matrix+i*p.N;
    double w=weight(h,i),d=p.sign(i)*h.d[i];
    for(int k=p.ptr[i];k<p.ptr[i+1];++k){
        int j=p.col[k];
        if(i==j)d+=p.val[k];
        else v[j]+=w*p.val[k]*weight(h,j);
    }
    v[i]=w*d*w;
}
__global__ void diagonal_scale(int n,Metric h,const double *x,double *y){
    int i=tid();if(i<n)y[i]=weight(h,i)*x[i];
}
struct Unmerged:PivotedLU {
    int n;
    Metric metric;
    double *rhs,*out;
    Unmerged(Pool& pool,int k):n(k),rhs(pool.alloc<double>(k)),out(pool.alloc<double>(k)){
        allocate_lu(pool,k);
    }
    void factor(Model p,Metric h,Report& report){
        metric=h;
        cuda_ok(cudaMemsetAsync(schur,0,size_t(n)*n*sizeof(double)));
        columns<<<blocks(n),B>>>(p,h,schur);
        factor_lu(n);++report.factors;
    }
    void solve(Report& report){
        diagonal_scale<<<blocks(n),B>>>(n,metric,rhs,out);
        solve_lu(n,out);
        diagonal_scale<<<blocks(n),B>>>(n,metric,out,out);
        ++report.solves;
    }
};
struct Dense:PivotedLU {
    Split a;
    cublasHandle_t handle=nullptr;
    double *small,*core,*work,*F,*rhs,*out;
    void setup(const Data& data,std::future<Border>& pending,Pool& pool,Report& report){
        auto start=Clock::now();
        auto b=pending.get();
        need(b.width,"no bounded dense interface");
        int k=b.width,m=b.exposed,N=b.total;
        std::vector<int> ex(m),aux(data.groups.size());
        for(int i=0;i<N;++i)if(b.extid[i]>=0)ex[b.extid[i]]=i;
        int j=data.size();
        for(size_t i=0;i<aux.size();++i)if(data.groups[i].size>clique){aux[i]=j;j+=2;}
        auto vec=[&](size_t n,bool zero=false){return pool.alloc<double>(n,zero);};
        a={k,m,int(b.pieces.size()),N,copy(pool,b.pos),copy(pool,b.order),copy(pool,b.owner),
           copy(pool,b.extid),copy(pool,ex),copy(pool,aux),pool.alloc<int>(1,true),copy(pool,b.pieces),
           vec(k*k,true),vec(k*m,true),vec(b.area,true),vec(b.area)};
        work=vec(b.area);F=vec(k*m);small=vec(m);core=vec(k);
        rhs=vec(N,true);out=vec(N,true);
        blas(cublasCreate(&handle));allocate_lu(pool,k);
        cuda_ok(cudaDeviceSynchronize());report.analysis=elapsed(start);
        if(std::getenv("CONIC_TRACE"))fprintf(stderr,"Interface %d, columns %d, blocks %d\n",k,m,a.np);
    }
    void factor(Model p,Metric h,Report& report){
        if(!report.factors&&p.N>p.n)fixed_entries<<<p.N-p.n,B>>>(p,a);
        metric_blocks<<<blocks(p.N),B>>>(p,h,a);
        invert_blocks<<<blocks(a.np),B>>>(a,work);
        int k=a.k,m=a.m;
        apply_inverse<<<blocks(k*m),B>>>(a,F);
        cuda_ok(cudaMemcpyAsync(schur,a.C,k*k*sizeof(double),cudaMemcpyDeviceToDevice));
        double minus=-1.,one=1.;
        blas(cublasDsyrkx(handle,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,k,m,&minus,a.E,k,F,k,&one,schur,k));
        mirror<<<blocks(k*k),B>>>(schur,k);
        factor_lu(k);
        need(!read_control(a.info),"singular block factor");
        report.factors++;
    }
    void solve(Report& report){
        int k=a.k,m=a.m;
        substitute<false><<<blocks(a.N),B>>>(a,rhs,out,small,core);
        double minus=-1.,one=1.,zero=0.;
        blas(cublasDgemv(handle,CUBLAS_OP_N,k,m,&minus,a.E,k,small,1,&one,core,1));
        solve_lu(k,core);
        blas(cublasDgemv(handle,CUBLAS_OP_T,k,m,&one,a.E,k,core,1,&zero,small,1));
        substitute<true><<<blocks(a.N),B>>>(a,rhs,out,small,core);
        report.solves++;
    }
    ~Dense(){if(handle)cublasDestroy(handle);}
};
}
