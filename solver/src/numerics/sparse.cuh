#pragma once
#include "../model/views.cuh"
#include <cuda_runtime.h>
#include <cstdint>
namespace gd {
__device__ __forceinline__ double project(double x,double lo,double hi){
    return x<lo?lo:x>hi?hi:x;
}
__device__ __forceinline__ double positive_max(double a,double b){
    return fmax(fabs(a),fabs(b));
}
// Every lane of the warp visits
// the same output coordinate. Never include a diagonal Q term in off.
// The grouping changes floating-point summation, not the splitting.
__device__ __forceinline__ double warp_add(double a){
    for(int h=16;h;h/=2)a+=__shfl_down_sync(0xffffffffu,a,h);
    return a;
}
__device__ __forceinline__ double warp_dot(const Mat &A,size_t j,const double *x,bool off){
    const int lane=int(threadIdx.x)&31;
    const size_t first=A.row_ptr[j],end=A.row_ptr[j+1];
    double v=0.;
    for(size_t t=first+lane;t<end;t+=32){
        const size_t i=A.col_ind[t];
        if(!off||i!=j)v=fma(A.values[t],x[i],v);
    }
    return warp_add(v);
}
__device__ inline double dot(Mat a,size_t i,const double *x){
    double v=0;
    for(size_t t=a.row_ptr[i];t<a.row_ptr[i+1];++t)
        v=fma(a.values[t],x[a.col_ind[t]],v);
    return v;
}
__device__ inline size_t position(Mat a,size_t i,size_t j){
    size_t lo=a.row_ptr[i],hi=a.row_ptr[i+1];
    while(lo<hi){
        size_t mid=(lo+hi)>>1;
        if(a.col_ind[mid]<j)lo=mid+1;else hi=mid;
    }
    return lo<a.row_ptr[i+1] && a.col_ind[lo]==j?lo:SIZE_MAX;
}
}
