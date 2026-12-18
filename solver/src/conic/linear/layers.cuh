#pragma once
#include "layers.hpp"
namespace conic::tree {
__global__ void assemble_tree(const Pivot *p,Values *v,double *a,int n,int split,int *bad){
    int i=tid();
    if(i<n&&!factor(p[i],v[i],a,split))atomicExch(bad,1);
}
template<bool reverse> __global__ void pass(const Pivot *p,const Values *v,int n,double *x){
    int i=tid();if(i>=n)return;
    if(reverse)backward(p[i],v[i],x);else forward(p[i],v[i],x);
}
__global__ void error(CSR graph,const int *ref,const double *b,const double *x,double *res){
    int i=tid();if(i>=graph.n)return;
    double v=b[i];
    for(int t=graph.row[i];t<graph.row[i+1];++t)
        v=fma(-graph.val[ref[t]],x[graph.col[t]],v);
    res[i]=v;
}
__global__ void add_delta(int n,const double *d,double *x){
    int i=tid();if(i<n)x[i]+=d[i];
}
// The last levels fit in one thread block. Complete them together,
// keeping the same summation order and exact inter-level dependencies.
template<bool update>
__global__ void tail(const Pivot *p,Values *v,const int *first,int m,
                     double *x,int split=0,int *bad=nullptr){
    for(int j=0;j<m;++j){
        for(int i=first[j]+threadIdx.x;i<first[j+1];i+=blockDim.x){
            if constexpr(update){
                if(!factor(p[i],v[i],x,split))atomicExch(bad,1);
            }else forward(p[i],v[i],x);
        }
        __syncthreads();
    }
    if constexpr(!update)for(int j=m;j-->0;){
        for(int i=first[j]+threadIdx.x;i<first[j+1];i+=blockDim.x)backward(p[i],v[i],x);
        __syncthreads();
    }
}
struct Levels {
    int *first=nullptr,short_levels=0;
    std::vector<int> level;
    Pivot *p=nullptr;
    Values *f=nullptr;
    CSR g{};
    int *ref=nullptr,*bad=nullptr,split=0,nnz=0,extra=0;
    double *a=nullptr,*delta=nullptr;
    bool setup(int primal,const std::vector<int>& row,const std::vector<int>& col,
               double *values,Pool& pool){
        Plan plan;
        if(!plan.build(primal,row,col))return false;
        split=primal;nnz=int(col.size());extra=plan.entries-nnz;
        g={int(row.size())-1,copy(pool,plan.ptr),copy(pool,plan.col),values};
        p=copy(pool,plan.pivots);
        ref=copy(pool,plan.pos);
        bad=pool.alloc<int>(1,true);
        a=pool.alloc<double>(plan.entries);
        f=pool.alloc<Values>(plan.pivots.size());
        delta=pool.alloc<double>(g.n);
        int j=int(plan.level.size())-1;
        while(j&&plan.level[j]-plan.level[j-1]<=512)--j;
        short_levels=int(plan.level.size())-1-j;
        if(short_levels)first=pool.upload(plan.level.data()+j,short_levels+1);
        plan.level.resize(j+1);
        level.swap(plan.level);
        if(std::getenv("CONIC_TRACE"))fprintf(stderr,"Elimination %d rows, %zu pivots, %zu layers\n",
                                              g.n,plan.pivots.size(),level.size()-1+short_levels);
        return true;
    }
    void update(){
        cuda_ok(cudaMemcpyAsync(a,g.val,nnz*sizeof(double),cudaMemcpyDeviceToDevice));
        if(extra)cuda_ok(cudaMemsetAsync(a+nnz,0,extra*sizeof(double)));
        for(int i=1;i<int(level.size());++i){
            int k=level[i-1],n=level[i]-k;
            assemble_tree<<<blocks(n),B>>>(p+k,f+k,a,n,split,bad);
        }
        if(short_levels)tail<true><<<1,B>>>(p,f,first,short_levels,a,split,bad);
        need(!gd::read_control(bad),"invalid sparse pivot");
    }
    void apply(double *x){
        int m=int(level.size())-1;
        for(int i=0;i<m;++i){
            int k=level[i],n=level[i+1]-k;
            pass<false><<<blocks(n),B>>>(p+k,f+k,n,x);
        }
        if(short_levels)tail<false><<<1,B>>>(p,f,first,short_levels,x);
        for(int i=m;i-->0;){
            int k=level[i],n=level[i+1]-k;
            pass<true><<<blocks(n),B>>>(p+k,f+k,n,x);
        }
    }
    void solve(const double *b,double *x){
        cuda_ok(cudaMemcpyAsync(x,b,g.n*sizeof(double),cudaMemcpyDeviceToDevice));
        apply(x);
        error<<<blocks(g.n),B>>>(g,ref,b,x,delta);
        apply(delta);
        add_delta<<<blocks(g.n),B>>>(g.n,delta,x);
    }
};
}
