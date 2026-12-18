#pragma once
#include "../../model/views.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <climits>
#include <cstdint>
#include <new>
#include <stdexcept>
#include <vector>
namespace gd {
inline void cuda_ok(cudaError_t code){
    if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));
}
inline void require(bool test,const char *why){
    if(!test)throw std::invalid_argument(why);
}
struct Pool {
    Pool()=default;
    Pool(const Pool&)=delete;
    Pool &operator=(const Pool&)=delete;
    std::vector<void*> allocations;
    size_t bytes=0,uploaded=0;
    template<class T> T *alloc(size_t count,bool zero=false){
        require(count<=SIZE_MAX/sizeof(T),"allocation size");
        if(!count)return nullptr;
        T *p=nullptr;
        allocations.push_back(nullptr);
        const auto err=cudaMalloc(&p,count*sizeof(T));
        if(err==cudaErrorMemoryAllocation){
            (void)cudaGetLastError();
            throw std::bad_alloc();
        }
        cuda_ok(err);
        allocations.back()=p;
        bytes+=count*sizeof(T);
        if(zero)cuda_ok(cudaMemsetAsync(p,0,count*sizeof(T)));
        return p;
    }
    template<class T> T *upload(const T *x,size_t count){
        if(!count)return nullptr;
        require(x!=nullptr,"null input");
        T *p=alloc<T>(count);
        cuda_ok(cudaMemcpy(p,x,count*sizeof(T),cudaMemcpyHostToDevice));
        uploaded+=count*sizeof(T);
        return p;
    }
    Mat matrix(size_t rows,size_t cols,size_t nnz){
        require(rows<INT_MAX && cols<INT_MAX && nnz<INT_MAX,"CSR index limit");
        return {rows,cols,nnz,alloc<size_t>(rows+1,true),alloc<size_t>(nnz),alloc<double>(nnz),0};
    }
    void clear(){for(auto p:allocations)if(p)cudaFree(p);allocations.clear();bytes=0;}
    ~Pool(){clear();}
};
template<class T> inline T read_control(const T *p){
    T a{};
    cuda_ok(cudaMemcpy(&a,p,sizeof(T),cudaMemcpyDeviceToHost));
    return a;
}
inline int blocks(size_t size,int threads=256){
    return int((size+threads-1)/threads);
}
__device__ __forceinline__ size_t idx(){
    return blockIdx.x*size_t(blockDim.x)+threadIdx.x;
}
}
