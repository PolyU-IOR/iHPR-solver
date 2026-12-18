#pragma once
#include "../state/model.cuh"
#include <cub/block/block_reduce.cuh>

namespace gd::price {
constexpr int T=256;

// The two HPR charts differ only in their step data and the forward
// correction for D1. The shadow is scratch until the end of the segment.
struct Step {
    const double *arg,*d,*ratio;
    double *y,*anchor,*delta,*out;
    int *bad,age;
    bool last;

    __device__ void save(size_t i,double value)const{
        if(delta)delta[i]=value-y[i];
        if(last){
            out[i]=value;
            if(delta)anchor[i]=y[i]=value;
        }else{
            double a=1./(age+2.);
            y[i]=fma(a,anchor[i],(1-a)*(2*value-y[i]));
        }
        if(!isfinite(value))atomicExch(bad,1);
    }
    __device__ double weight(size_t b,size_t group)const{
        return ratio?d[group]*(*ratio):1./d[b];
    }
    __device__ double read(Model p,size_t j,double h)const{
        double v=fma(-h,dot(p.A,j,arg)-p.soc_rhs[j],y[j]);
        if(!isfinite(v))atomicExch(bad,1);
        return v;
    }
};
struct Projection {
    double head,factor;
    __device__ Projection(double v,double norm){
        factor=norm<=v?1.:norm<=-v?0.:.5*(1+v/norm);
        head=norm<=v?v:norm<=-v?0.:.5*v+.5*norm;
    }
};
template<int Dim> __device__ void serial(Model p,Step s,size_t b,size_t e,double h){
    double small[Dim?Dim:1];
    double *v=Dim?small:s.out+b;
    int n=Dim?Dim:int(e-b);
    double peak=0.;
    for(int k=0;k<n;k++){
        v[k]=s.read(p,b+k,h);
        if(k)peak=fmax(peak,fabs(v[k]));
    }
    double sum=0.;
    if(peak>0.)for(int k=1;k<n;k++){
        double t=v[k]/peak;
        sum=fma(t,t,sum);
    }
    Projection proj(v[0],peak*sqrt(sum));
    s.save(b,proj.head);
    for(int k=1;k<n;k++)s.save(b+k,proj.factor*v[k]);
}
template<bool Wide> __global__ void rows(Model p,Step s,size_t start,size_t n){
    size_t i=idx()/(Wide?32:1)+start,m=p.A.nrow-p.qc.cone_dim;
    if(i>=n)return;
    if(i<m){
        double z=Wide?warp_dot(p.A,i,s.arg,false):dot(p.A,i,s.arg);
        if(Wide&&(threadIdx.x&31))return;
        if(!s.ratio){
            double d=s.d[i],r=fma(-d,s.y[i],z);
            s.save(i,(project(r,p.AL[i],p.AU[i])-r)/d);
        }else{
            double h=s.weight(i,i),r=fma(-h,z,s.y[i]);
            double l=fma(h,p.AL[i],r),u=fma(h,p.AU[i],r);
            if(!(h>0.)||!isfinite(h)||!isfinite(r))atomicExch(s.bad,1);
            s.save(i,l>0?l:u<0?u:0.);
        }
    }else{
        size_t b=p.row_cone_offsets[i-m],e=p.row_cone_offsets[i-m+1];
        double h=s.weight(b,i);
        if(!(h>0.)||!isfinite(h)){atomicExch(s.bad,1);return;}
        if(e-b==3)serial<3>(p,s,b,e,h);
        else if(e-b==4)serial<4>(p,s,b,e,h);
        else serial<0>(p,s,b,e,h);
    }
}
// The peak rescales the norm to handle extremes in the input units.
struct Max {
    __device__ double operator()(double a,double b)const{return fmax(a,b);}
};
static __global__ void parallel(Model p,Step s){
    using Sum=cub::BlockReduce<double,T>;
    __shared__ Sum::TempStorage tmp;
    __shared__ double peak,factor;
    size_t c=blockIdx.x,b=p.row_cone_offsets[c],e=p.row_cone_offsets[c+1];
    double h=s.weight(b,p.A.nrow-p.qc.cone_dim+c);
    if(!(h>0.)||!isfinite(h)){
        if(!threadIdx.x)atomicExch(s.bad,1);
        return;
    }
    double v=0.;
    for(size_t j=b+threadIdx.x;j<e;j+=T){
        double a=s.out[j]=s.read(p,j,h);
        if(j!=b)v=fmax(v,fabs(a));
    }
    v=Sum(tmp).Reduce(v,Max{});
    if(!threadIdx.x)peak=v;
    __syncthreads();
    double q=0.;
    if(peak>0.)for(size_t j=b+1+threadIdx.x;j<e;j+=T){
        double a=s.out[j]/peak;
        q=fma(a,a,q);
    }
    q=Sum(tmp).Sum(q);
    if(!threadIdx.x){
        Projection r(s.out[b],peak*sqrt(q));
        factor=r.factor;
        s.save(b,r.head);
    }
    __syncthreads();
    for(size_t j=b+1+threadIdx.x;j<e;j+=T)s.save(j,factor*s.out[j]);
}
struct Plan {
    size_t start,n,tiles;
    explicit Plan(const Model &p,bool wide=false){
        size_t m=p.A.nrow-p.qc.cone_dim,cones=p.num_row_cones;
        start=wide||p.A.nnz>32*p.A.nrow?m:0;
        tiles=p.qc.cone_dim>=64*cones?cones:0;
        n=m+cones-tiles;
    }
    int launches()const{return int(start!=0)+int(n>start)+int(tiles!=0);}
    void operator()(Model p,Step s,cudaStream_t stream=nullptr)const{
        if(start)rows<true><<<blocks(start*32),T,0,stream>>>(p,s,0,start);
        if(n>start)rows<false><<<blocks(n-start),T,0,stream>>>(p,s,start,n);
        if(tiles)parallel<<<int(tiles),T,0,stream>>>(p,s);
    }
};
}
