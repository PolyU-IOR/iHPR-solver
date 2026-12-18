#ifndef CCONV_DEVICE_CORE_CUH
#define CCONV_DEVICE_CORE_CUH
#include "../../../include/ihpr/api.h"
#include "../../../include/ihpr/input.h"
#include "../../common/ihpr_clock.hpp"
#include "../../gpu/memory/pool.cuh"
#include "../../numerics/metric.cuh"
namespace gd {
struct Problem{
    ihpr_time::Phases timing;
    Pool data;
    Model p{};
    // Index of the QC for each lifted row, excluding the linear prefix.
    int *cone=nullptr;
    size_t h2d=0;
    explicit Problem(const CCFile &file);
};
struct Point{double *x,*y,*z;};
inline Point point(Pool &s,const Model &p,bool init=false){
    return {s.alloc<double>(p.Q.ncol,init),s.alloc<double>(p.A.nrow,init),s.alloc<double>(p.Q.ncol,init)};
}
inline void copy_point(const Model &p,Point a,Point b){
    cuda_ok(cudaMemcpyAsync(a.x,b.x,p.Q.ncol*sizeof(double),cudaMemcpyDeviceToDevice));
    cuda_ok(cudaMemcpyAsync(a.z,b.z,p.Q.ncol*sizeof(double),cudaMemcpyDeviceToDevice));
    if(p.A.nrow)cuda_ok(cudaMemcpyAsync(a.y,b.y,p.A.nrow*sizeof(double),cudaMemcpyDeviceToDevice));
}
}
#include "../../numerics/sparse.cuh"
#endif
