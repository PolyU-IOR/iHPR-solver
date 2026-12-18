#include "row_sparsify_kernels.cuh"
#include <cub/device/device_scan.cuh>
#include <cmath>

namespace hprlp { namespace row_sparsify {
namespace {
constexpr int threads = 256;
// Stable merge-path partition. Equal column IDs take A before B.
__device__ std::int64_t partition(std::int64_t diagonal, const int* a,
                                std::int64_t na, const int* b, std::int64_t nb) {
    std::int64_t lo = diagonal > nb ? diagonal - nb : 0;
    std::int64_t hi = diagonal < na ? diagonal : na;
    while (lo <= hi) {
        auto x = lo + (hi-lo)/2, y = diagonal-x;
        if (x>0 && y<nb && a[x-1]>b[y]) hi=x-1;
        else if (y>0 && x<na && b[y-1]>=a[x]) lo=x+1;
        else return x;
    }
    return lo;
}
// Each thread owns a contiguous interval in the stable merged stream.
// Duplicates can straddle intervals: test their global A/B neighbors.
__device__ std::int64_t merge_chunk(const int* ai, const double* av, std::int64_t na,
                                  const int* bi, const double* bv, std::int64_t nb,
                                  int alpha, int& bad, int* out_i, double* out_v,
                                  std::int64_t destination) {
    auto length=na+nb;
    auto begin=length*threadIdx.x/blockDim.x;
    auto end=length*(threadIdx.x+1)/blockDim.x;
    auto p=partition(begin,ai,na,bi,nb), q=begin-p;
    std::int64_t count=0;
    for (auto d=begin; d<end; ++d) {
        int col; double value; bool emit;
        if (p<na && (q==nb || ai[p]<=bi[q])) {
            col=ai[p];value=av[p];
            if (!isfinite(value) || (p>0 && ai[p-1]>=col)) bad=1;
            bool shared=q<nb && bi[q]==col;
            if (shared && value!=alpha*bv[q]) bad=1;
            emit=!shared && value!=0; ++p;
        } else {
            col=bi[q];value=-alpha*bv[q];
            if (!isfinite(bv[q]) || (q>0 && bi[q-1]>=col)) bad=1;
            bool shared=p>0 && ai[p-1]==col;
            emit=!shared && value!=0; ++q;
        }
        if (emit) {
            if (out_i) {out_i[destination+count]=col;out_v[destination+count]=value;}
            ++count;
        }
    }
    return count;
}
__global__ void validate_kernel(int count,int columns,const Candidate* pairs,
                                const std::int64_t* ptr,const int* ids,
                                const double* values,Decision* decisions) {
    int k=blockIdx.x;if(k>=count) return;
    auto pair=pairs[k];
    if(pair.row==pair.parent) {if(threadIdx.x==0) decisions[k]={0,0,0,0};return;}
    auto a=ptr[pair.row],b=ptr[pair.parent];
    auto na=ptr[pair.row+1]-a,nb=ptr[pair.parent+1]-b;
    int alpha=values[a]==values[b]?1:values[a]==-values[b]?-1:0;
    double rhs=0;int bad=alpha==0;
    if(pair.rhs==alpha*pair.parent_rhs) rhs=0;
    else if(pair.parent_rhs==0) rhs=pair.rhs;
    else if(pair.rhs==0) rhs=-alpha*pair.parent_rhs;
    else bad=1;
    // Certify merge-path's ordering precondition independently. A merge of
    // unsorted rows cannot itself be relied on to visit every invalid entry.
    for(auto k=std::int64_t(threadIdx.x);k<na;k+=blockDim.x)
        if(!isfinite(values[a+k]) || ids[a+k]<0 || ids[a+k]>=columns ||
           (k>0 && ids[a+k-1]>=ids[a+k])) bad=1;
    for(auto k=std::int64_t(threadIdx.x);k<nb;k+=blockDim.x)
        if(!isfinite(values[b+k]) || ids[b+k]<0 || ids[b+k]>=columns ||
           (k>0 && ids[b+k-1]>=ids[b+k])) bad=1;
    __shared__ std::int64_t sizes[threads];__shared__ int errors[threads];
    errors[threadIdx.x]=bad;__syncthreads();
    for(int offset=threads/2;offset;offset/=2) {
        if(threadIdx.x<offset) errors[threadIdx.x]|=errors[threadIdx.x+offset];
        __syncthreads();
    }
    if(errors[0]) {
        if(threadIdx.x==0) decisions[k]={0,rhs,alpha,0};
        return;
    }
    __syncthreads(); // All warps consumed errors[0] before it is reused below.
    auto size=merge_chunk(ids+a,values+a,na,ids+b,values+b,nb,alpha,bad,nullptr,nullptr,0);
    sizes[threadIdx.x]=size;errors[threadIdx.x]=bad;__syncthreads();
    for(int offset=threads/2;offset;offset/=2) {
        if(threadIdx.x<offset) {sizes[threadIdx.x]+=sizes[threadIdx.x+offset];errors[threadIdx.x]|=errors[threadIdx.x+offset];}
        __syncthreads();
    }
    if(threadIdx.x==0) decisions[k]={sizes[0],rhs,alpha,
        !errors[0] && sizes[0]>0 && sizes[0]<=na/2};
}
__global__ void copy_unchanged(int rows,const int* parents,const std::int64_t* old_ptr,
                              const int* old_ids,const double* old_values,
                              const std::int64_t* new_ptr,int* ids,double* values) {
    std::int64_t row=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(row>=rows || parents[row]>=0) return;
    auto destination=new_ptr[row];
    for(auto k=old_ptr[row];k<old_ptr[row+1];++k,++destination) {
        ids[destination]=old_ids[k];values[destination]=old_values[k];
    }
}
__global__ void fill_changed(int count,const Candidate* pairs,const Decision* decisions,
                            const int* parents,const std::int64_t* old_ptr,
                            const int* old_ids,const double* old_values,
                            const std::int64_t* new_ptr,int* ids,double* values) {
    int k=blockIdx.x;if(k>=count) return;
    auto pair=pairs[k];if(parents[pair.row]!=pair.parent) return;
    auto a=old_ptr[pair.row],b=old_ptr[pair.parent];
    auto na=old_ptr[pair.row+1]-a,nb=old_ptr[pair.parent+1]-b;
    int bad=0;auto decision=decisions[k];
    auto size=merge_chunk(old_ids+a,old_values+a,na,old_ids+b,old_values+b,nb,
                          decision.alpha,bad,nullptr,nullptr,0);
    __shared__ std::int64_t offsets[threads];offsets[threadIdx.x]=size;__syncthreads();
    if(threadIdx.x==0) {
        std::int64_t running=0;
        for(int t=0;t<threads;++t) {auto value=offsets[t];offsets[t]=running;running+=value;}
    }
    __syncthreads();
    merge_chunk(old_ids+a,old_values+a,na,old_ids+b,old_values+b,nb,
                decision.alpha,bad,ids,values,new_ptr[pair.row]+offsets[threadIdx.x]);
}
__global__ void restore_kernel(int count,const int* rows,const int* parents,
                               const int* alpha,const double* input,double* output) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    // Host-certified unique parents. Every thread reads immutable input.
    if(k<count) output[parents[k]]=input[parents[k]]-alpha[k]*input[rows[k]];
}
}
cudaError_t validate_pairs_gpu(int count,int columns,const Candidate* pairs,const std::int64_t* ptr,
                             const int* ids,const double* values,Decision* decisions) {
    validate_kernel<<<count,threads>>>(count,columns,pairs,ptr,ids,values,decisions);
    return cudaGetLastError();
}
cudaError_t scan_lengths_gpu(int count,const std::int64_t* lengths,std::int64_t* offsets,
                            void* temporary,std::size_t& bytes) {
    return cub::DeviceScan::ExclusiveSum(temporary,bytes,lengths,offsets,count);
}
cudaError_t materialize_gpu(int rows,int count,const Candidate* pairs,const Decision* decisions,
                           const int* parents,const std::int64_t* old_ptr,const int* old_ids,
                           const double* old_values,const std::int64_t* new_ptr,int* ids,double* values) {
    copy_unchanged<<<(std::int64_t(rows)+127)/128,128>>>(rows,parents,old_ptr,old_ids,old_values,new_ptr,ids,values);
    auto error=cudaGetLastError();if(error!=cudaSuccess) return error;
    fill_changed<<<count,threads>>>(count,pairs,decisions,parents,old_ptr,old_ids,old_values,new_ptr,ids,values);
    return cudaGetLastError();
}
cudaError_t restore_dual_gpu(int count,const int* rows,const int* parents,const int* alpha,
                            const double* input,double* output) {
    restore_kernel<<<(count+127)/128,128>>>(count,rows,parents,alpha,input,output);
    return cudaGetLastError();
}
}}
