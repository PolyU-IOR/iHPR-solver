#pragma once
#include "front.hpp"
#include "../state/model.cuh"

namespace conic {
struct Interface {
    int jobs,n,nnz,*inside,*edge,*core,*gather,*scatter,*source,*bad;
    Patch *jobspec;
    double *val,*z,*x,*rhs;
    __device__ double entry(const double *v,int k)const{
        int q=gather[k];return q<0?0.:v[q];
    }
};
// The lower CSR has sorted columns. Use the last match, or -1 for a structural zero.
__device__ int lower_slot(const int *ptr,const int *col,int i,int j){
    int r=i>j?i:j,c=i>j?j:i;
    int first=ptr[r],lo=first,hi=ptr[r+1];
    while(lo<hi){
        int mid=lo+(hi-lo)/2;
        if(col[mid]<=c)lo=mid+1;else hi=mid;
    }
    return lo>first&&col[lo-1]==c?lo-1:-1;
}
// Each warp fills one disjoint pair of row-major blocks B and E.
__global__ void map_gather(Interface s,const int *ptr,const int *col){
    int job=int(gd::idx()/32);if(job>=s.jobs)return;
    auto b=s.jobspec[job];
    int square=b.n*b.n;
    for(int k=threadIdx.x%32;k<square+b.n*b.m;k+=32){
        bool cross=k>=square;
        int t=cross?k-square:k,width=cross?b.m:b.n;
        int i=s.inside[b.first+t/width];
        int j=cross?s.core[s.edge[b.adj+t%width]]:s.inside[b.first+t%width];
        s.gather[b.base+k]=lower_slot(ptr,col,i,j);
    }
}
__global__ void init_matrix(Interface s,const double *v){
    int i=tid();if(i>=s.nnz)return;
    int k=s.source[i];s.val[i]=k<0?0.:v[k];
}
// One warp per component. Implicit row pivoting leaves each pivot lane
// holding a row of B^-1. Store B^-1 and T=B^-1 E in component order.
constexpr int wide_order=20;
template<int width> __global__ void local_inverse(Interface s,const double *v){
    int job=int(gd::idx()/32),l=threadIdx.x%32;
    if(job>=s.jobs)return;
    auto b=s.jobspec[job];
    if(b.n>width||(width>order_limit&&b.n<=order_limit))return;
    double x[width];
    bool active=l<b.n;
    #pragma unroll
    for(int j=0;j<width;j++)
        x[j]=active&&j<b.n?s.entry(v,b.base+l*b.n+j):0.;
    int row=-1,col=-1;
    constexpr unsigned mask=0xffffffff;
    unsigned valid=__ballot_sync(mask,active);
    // Exchange one right-hand-side component and one unknown.
    // The chosen lane p will store row j, and column j now represents p.
    #pragma unroll
    for(int j=0;j<width;j++){
        if(j>=b.n)break;
        double d=active?fabs(x[j]):-1;
        for(int h=16;h;h/=2)d=fmax(d,__shfl_xor_sync(mask,d,h));
        int p=__ffs(__ballot_sync(mask,active&&fabs(x[j])==d))-1;
        if(!(d>0)||!isfinite(d)||p<0){if(!l)atomicExch(s.bad,1);return;}
        double inv=1./__shfl_sync(mask,x[j],p);
        double t=(l==p?1.:x[j])*inv;
        if(l==p){row=j;active=false;}
        if(l==j)col=p;
        #pragma unroll
        for(int k=0;k<width;k++)
            x[k]=k==j?t:fma(-t,__shfl_sync(mask,x[k],p),l==p?0.:x[k]);
    }
    if(l>=b.n)return;
    int index[width];
    #pragma unroll
    for(int j=0;j<width;j++)if(j<b.n){
        index[j]=__shfl_sync(valid,col,j);
        s.z[b.base+row*b.n+index[j]]=x[j];
    }
    int e=b.base+b.n*b.n;
    for(int j=0;j<b.m;j++){
        double t=0.;
        #pragma unroll
        for(int k=0;k<width;k++)if(k<b.n)t+=x[k]*s.entry(v,e+index[k]*b.m+j);
        s.z[e+row*b.m+j]=t;
    }
}
__global__ void add_schur(Interface s,const double *v){
    // A failed pivot leaves its inverse unwritten.
    int job=int(gd::idx()/32);if(job>=s.jobs||*s.bad)return;
    auto b=s.jobspec[job];
    int a=b.base+b.n*b.n;
    for(int k=threadIdx.x%32;k<b.m*b.m;k+=32){
        int i=k/b.m,j=k%b.m;if(i<j)continue;
        double t=0.;
        for(int l=0;l<b.n;++l)t+=s.entry(v,a+l*b.m+i)*s.z[a+l*b.m+j];
        atomicAdd(s.val+s.scatter[b.tri+i*(i+1)/2+j],-t);
    }
}
__global__ void core_rhs(Interface s,const double *rhs){
    int i=tid();if(i<s.n)s.rhs[i]=rhs[s.core[i]];
}
__global__ void reduce_rhs(Interface s,const double *rhs){
    int job=int(gd::idx()/16),l=threadIdx.x%16;
    if(job>=s.jobs)return;
    auto b=s.jobspec[job];if(l>=b.m)return;
    double t=0;
    for(int j=0;j<b.n;++j)t+=s.z[b.base+b.n*b.n+j*b.m+l]*rhs[s.inside[b.first+j]];
    atomicAdd(s.rhs+s.edge[b.adj+l],-t);
}
__global__ void backsolve(Interface s,const double *rhs,double *out){
    size_t index=gd::idx();
    if(index<size_t(s.n))out[s.core[index]]=s.x[index];
    int job=int(index/16),l=threadIdx.x%16;
    if(job>=s.jobs)return;
    auto b=s.jobspec[job];
    for(;l<b.n;l+=16){
        double t=0;
        for(int i=0;i<b.n;++i)t+=s.z[b.base+l*b.n+i]*rhs[s.inside[b.first+i]];
        for(int j=0;j<b.m;++j)t-=s.z[b.base+b.n*b.n+l*b.m+j]*s.x[s.edge[b.adj+j]];
        out[s.inside[b.first+l]]=t;
    }
}
struct Condensed {
    Interface s{};
    bool wide=false;
    int *ptr,*col;
    void init(const std::vector<int>& row,const std::vector<int>& index,Pool& pool,int size,
              const int *offset,const int *column,Condensed *second=nullptr,bool require_gain=false,bool widen=false){
        constexpr int deg=6;
        auto t=Clock::now();
        Front f(row,index,deg,widen?wide_order:order_limit,size);
        if(f.patch.empty())return;
        int n=int(f.core.size()),jobs=int(f.patch.size()),nnz=int(f.col.size());
        if(require_gain&&(2*f.core.size()>=row.size()||2*f.col.size()>=index.size()))return;
        wide=widen&&std::any_of(f.patch.begin(),f.patch.end(),[](Patch b){return b.n>order_limit;});
        s={jobs,n,nnz,copy(pool,f.inside),copy(pool,f.edge),copy(pool,f.core),
           pool.alloc<int>(f.slots),copy(pool,f.scatter),copy(pool,f.source),pool.alloc<int>(1,true),
           copy(pool,f.patch),pool.alloc<double>(nnz,true),pool.alloc<double>(f.slots),
           pool.alloc<double>(n,true),pool.alloc<double>(n,true)};
        ptr=copy(pool,f.row);col=copy(pool,f.col);
        map_gather<<<blocks(jobs,8),B>>>(s,offset,column);
        // Preserve the sorted split between physical and auxiliary
        // indices. Reuse the same small-block kernels on sparse cores.
        if(second&&n>=4096&&nnz<=4LL*n){
            int physical=int(std::lower_bound(f.core.begin(),f.core.end(),size)-f.core.begin());
            second->init(f.row,f.col,pool,physical,ptr,col,nullptr,true);
        }
        if(std::getenv("CONIC_TRACE"))fprintf(stderr,"Condense %zu -> %d, jobs %d, area %zu, time %.5g\n",
                                                  row.size()-1,n,jobs,size_t(f.slots),elapsed(t));
    }
    void form(const double *values){
        init_matrix<<<blocks(s.nnz),B>>>(s,values);
        local_inverse<order_limit><<<blocks(s.jobs,8),B>>>(s,values);
        if(wide)local_inverse<wide_order><<<blocks(s.jobs,8),B>>>(s,values);
        add_schur<<<blocks(s.jobs,8),B>>>(s,values);
        need(!read_control(s.bad),"bad local pivot");
    }
    void reduce(const double *rhs){
        core_rhs<<<blocks(s.n),B>>>(s,rhs);
        reduce_rhs<<<blocks(s.jobs,16),B>>>(s,rhs);
    }
    void recover(const double *rhs,double *out){
        backsolve<<<std::max(blocks(s.jobs,16),blocks(s.n)),B>>>(s,rhs,out);
    }
};
}
