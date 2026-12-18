#pragma once
#include <cuda_runtime.h>
namespace gd {
// Summable metric changes in the matrix-free HPR continuation.
__device__ inline double adjusted(double old,double proposed,int steps){
    constexpr int full=1<<18;
    if(steps<=full)return proposed;
    double w=double(full)/steps;
    return fma(w*w,proposed-old,old);
}
}
