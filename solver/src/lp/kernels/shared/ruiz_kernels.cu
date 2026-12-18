#include "ruiz_kernels.cuh"
#include <algorithm>
#include <cmath>

namespace hprlp {
namespace {
constexpr int kThreads = 256;
inline int row_blocks(int m) { return static_cast<int>((std::int64_t(m)+kThreads-1)/kThreads); }

template<class Offset>
__global__ void find_long_rows(int m, const Offset* ptr, int* rows, int* count) {
    const std::int64_t r=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(r<m && ptr[r+1]-ptr[r]>kRuizLongRowThreshold) {
        const int slot=atomicAdd(count,1);
        if(rows) rows[slot]=static_cast<int>(r);
    }
}

template<class Offset, bool Divide>
__global__ void short_rows(int m, const Offset* ptr, double* values,
                           const double* scale, double* norms) {
    const std::int64_t r=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(r>=m) return;
    const std::int64_t start=ptr[r],end=ptr[r+1];
    if(end-start>kRuizLongRowThreshold) return;
    if constexpr(Divide) {
        for(std::int64_t k=start;k<end;++k) values[k]/=scale[r];
    } else {
        double maximum=0.0;
        for(std::int64_t k=start;k<end;++k) {
            if(maximum<fabs(values[k])) maximum=fabs(values[k]);
        }
        double norm=sqrt(maximum);
        norms[r]=norm<1e-15?1.0:norm;
    }
}

template<class Offset, bool Divide>
__global__ void long_rows(const Offset* ptr, const int* rows, double* values,
                          const double* scale, double* norms) {
    const int r=rows[blockIdx.x];
    const std::int64_t start=ptr[r],end=ptr[r+1];
    if constexpr(Divide) {
        const double factor=scale[r];
        for(std::int64_t k=start+threadIdx.x;k<end;k+=blockDim.x) values[k]/=factor;
    } else {
        double maximum=0.0;
        for(std::int64_t k=start+threadIdx.x;k<end;k+=blockDim.x)
            maximum=fmax(maximum,fabs(values[k]));
        for(int offset=16;offset>0;offset/=2)
            maximum=fmax(maximum,__shfl_down_sync(0xffffffffu,maximum,offset));
        __shared__ double warp_max[kThreads/32];
        const int lane=threadIdx.x%32,warp=threadIdx.x/32;
        if(lane==0) warp_max[warp]=maximum;
        __syncthreads();
        if(warp==0) {
            maximum=lane<kThreads/32?warp_max[lane]:0.0;
            for(int offset=16;offset>0;offset/=2)
                maximum=fmax(maximum,__shfl_down_sync(0xffffffffu,maximum,offset));
            if(lane==0) { const double norm=sqrt(maximum); norms[r]=norm<1e-15?1.0:norm; }
        }
    }
}

template<class Column>
__global__ void columns(std::int64_t nnz,const Column* col,double* values,const double* scale) {
    const std::int64_t stride=std::int64_t(gridDim.x)*blockDim.x;
    for(std::int64_t k=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;k<nnz;k+=stride)
        values[k]/=scale[col[k]];
}

template<class Offset,bool Divide>
void launch_rows(const sparseMatrix* A,const Offset* ptr,const int* rows,int count,
                 const double* scale,double* norms) {
    if(A->row>0) short_rows<Offset,Divide><<<row_blocks(A->row),kThreads>>>(A->row,ptr,A->value,scale,norms);
    if(count>0) long_rows<Offset,Divide><<<count,kThreads>>>(ptr,rows,A->value,scale,norms);
}
}

void ruiz_find_long_rows(const sparseMatrix* A,int* rows,int* count) {
    if(A->row<=0) return;
    if(hprlp_sparse_has_64bit_offsets(A))
        find_long_rows<<<row_blocks(A->row),kThreads>>>(A->row,A->rowPtr64,rows,count);
    else find_long_rows<<<row_blocks(A->row),kThreads>>>(A->row,A->rowPtr,rows,count);
}

void ruiz_long_row_max_norm(const sparseMatrix* A,const int* rows,int count,double* result) {
    if(hprlp_sparse_has_64bit_offsets(A)) launch_rows<std::int64_t,false>(A,A->rowPtr64,rows,count,nullptr,result);
    else launch_rows<int,false>(A,A->rowPtr,rows,count,nullptr,result);
}

void ruiz_long_row_divide(const sparseMatrix* A,const int* rows,int count,const double* scale) {
    if(hprlp_sparse_has_64bit_offsets(A)) launch_rows<std::int64_t,true>(A,A->rowPtr64,rows,count,scale,nullptr);
    else launch_rows<int,true>(A,A->rowPtr,rows,count,scale,nullptr);
}

void ruiz_column_divide(const sparseMatrix* A,const double* scale) {
    if(A->numElements<=0) return;
    const int blocks=static_cast<int>(std::min<std::int64_t>(65535,(A->numElements-1)/kThreads+1));
    if(hprlp_sparse_has_64bit_column_indices(A)) columns<<<blocks,kThreads>>>(A->numElements,A->colIndex64,A->value,scale);
    else columns<<<blocks,kThreads>>>(A->numElements,A->colIndex,A->value,scale);
}
}
