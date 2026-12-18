#pragma once
#include "../state/model.cuh"

// Shared by range checks, epigraphs and weighted box projections.
namespace gd::reduced::merit {
__device__ void maximum(double *x,double a){
    atomicMax(reinterpret_cast<unsigned long long*>(x),__double_as_longlong(fabs(a)));
}
// sum[0] holds the directional derivative. sum[1] is the smooth
// curvature and sum[2+i] holds the remaining increase for step 2^-i.
__global__ void select_step(const double *sum,int n,int *code){
    if(sum[0]<0.)for(int i=0;i<n;++i){
        double a=ldexp(1.,-i);
        if(sum[i+2]+.5*a*a*sum[1]<=-.999*a*sum[0]){*code=i;return;}
    }
    *code=-1;
}
__global__ void converged(const double *norm,double eps,int *code){
    *code=isfinite(*norm)&&*norm<=eps;
}
}
