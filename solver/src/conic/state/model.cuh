#pragma once
#include "../../../include/ihpr/conic.h"
#include "../../model/cbf.hpp"
#include "../../common/ihpr_clock.hpp"
#include "../../gpu/memory/pool.cuh"
#include "../../numerics/metric.cuh"
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <chrono>
#include <cmath>
#include <numeric>
#include <cstdio>

namespace conic {
using gd::Pool;
using gd::cuda_ok;
using gd::read_control;
using gd::blocks;
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
constexpr int B=256;
constexpr double hroot=.707106781186547524400844362104849;
#include "../kernels/primitives.inc.cu"
#include "../presolve/graph.inc.cu"
struct Model {
    int n,N,ng;
    int *ptr,*col,*group;
    Group *g;
    double *val,*q,*us,*vs;
    double offset,sense;
    bool wide=false,quadratic=false,compensate=false;
    int *large=nullptr,tiles=0;
    int *hubs=nullptr,nhubs=0;
    int grid(int rows)const{return blocks(rows,wide?B/32:B);}
    __device__ int row()const{return wide?int(blockIdx.x)*(B/32)+threadIdx.x/32:tid();}
    __device__ int lane()const{return wide?(threadIdx.x&31):0;}
    __device__ int sign(int i)const{return i<n?-1:1;}
    __device__ double mul(int i,const double *u)const{
        double y=0;
        for(int k=ptr[i]+lane();k<ptr[i+1];k+=wide?32:1)y=fma(val[k],u[col[k]],y);
        if(wide)for(int j=16;j;j/=2)y+=__shfl_down_sync(0xffffffff,y,j);
        return y;
    }
};
#include "../kernels/incidence.inc.cu"
struct State {double *u,*v,*r;};
#include "../cones/blocks.inc.cu"
#include "../scaling/balance.inc.cu"
inline Model upload(const Data& a,const Graph& s,Pool& pool,bool qp=false,ihpr_time::Phases *timer=nullptr){
    const int N=a.size(),ng=int(a.groups.size());
    if(timer)timer->uploading();
    Model p{a.n,N,ng,copy(pool,s.ptr),copy(pool,s.col),copy(pool,s.group),copy(pool,a.groups),
            copy(pool,s.val),copy(pool,a.q),nullptr,nullptr,
            a.offset*a.sense,double(a.sense)};
    if(s.ptr.empty())build_graph(p,a,pool,timer);
    else if(timer){cuda_ok(cudaDeviceSynchronize());timer->uploaded();}
    p.us=pool.alloc<double>(N);p.vs=pool.alloc<double>(N);
    p.wide=!qp&&a.edges.size()*2>=size_t(p.N)*12;
    std::vector<int> groups;
    for(int k=0;k<ng;k++)if(a.groups[k].size>tiled)groups.push_back(k);
    p.large=copy(pool,groups);p.tiles=int(groups.size());
    p.quadratic=a.quadratic;
    p.compensate=qp;
    if(!p.compensate&&!s.ptr.empty()&&!p.wide){
        groups.clear();
        for(int i=0;i<N;i++)if(s.ptr[i+1]-s.ptr[i]>=large_row)groups.push_back(i);
        p.hubs=copy(pool,groups);p.nhubs=int(groups.size());
        if(p.nhubs&&std::getenv("CONIC_TRACE"))fprintf(stderr,"Large rows: %d\n",p.nhubs);
    }
    unit<<<blocks(N),B>>>(N,p.us);
    unit<<<blocks(N),B>>>(N,p.vs);
    return p;
}
#include "../scaling/equilibrate.inc.cu"
#include "../postsolve/recover.inc.cu"
#include "../verification/original.inc.cu"
#include "../cones/domain.inc.cu"
#include "../verification/audit.inc.cu"
}
