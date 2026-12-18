#include "../../../src/lp/scaling/ruiz.h"
#include "../../../src/lp/kernels/shared/scaling_kernels.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static void check(cudaError_t e) {
    if(e!=cudaSuccess){std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e));std::exit(2);}
}
template<class T> static T* upload(const std::vector<T>& v) {
    T* p=nullptr;check(cudaMalloc(&p,std::max(size_t(1),v.size())*sizeof(T)));
    if(!v.empty())check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;
}
static void same(const char* stage,const std::vector<double>& expected,double* actual) {
    std::vector<double> got(expected.size());
    if(!got.empty())check(cudaMemcpy(got.data(),actual,got.size()*sizeof(double),cudaMemcpyDeviceToHost));
    for(size_t i=0;i<got.size();++i)if(std::memcmp(&got[i],&expected[i],sizeof(double))){
        std::fprintf(stderr,"FAIL %s at %zu: expected %.17g got %.17g\n",stage,i,expected[i],got[i]);std::exit(1);
    }
}
static void fixture(int format,const std::vector<int>& degrees) {
    int m=int(degrees.size()),n=513;std::vector<int> ptr(m+1),idx;std::vector<double> values;
    for(int r=0;r<m;++r){
        for(int j=0;j<degrees[r];++j){
            idx.push_back((j*31+r)%n);
            double v=(j%37-18)*std::ldexp(1.03125,(j%81)-40);
            // Include the zero-norm cutoff and the full finite double range
            // in both one-thread rows and block-cooperative rows.
            switch(r%11) {
                case 1:v=std::nextafter(1e-30,0.0);break;
                case 2:v=1e-30;break;
                case 3:v=std::nextafter(1e-30,1.0);break;
                case 4:v=std::numeric_limits<double>::max()/2;break;
                case 5:v=std::numeric_limits<double>::denorm_min();break;
                case 6:v=std::numeric_limits<double>::min();break;
                default:break;
            }
            values.push_back(r%7==0?0.0:v);
        }
        ptr[r+1]=int(idx.size());
    }
    sparseMatrix A{};A.row=m;A.col=n;A.numElements=idx.size();
    if(format==0){A.rowPtr=upload(ptr);A.colIndex=upload(idx);}
    else{
        A.rowPtr64=upload(std::vector<std::int64_t>(ptr.begin(),ptr.end()));
        if(format==1)A.colIndex=upload(idx);
        else A.colIndex64=upload(std::vector<std::int64_t>(idx.begin(),idx.end()));
    }
    A.value=upload(values);
    auto ref_values=upload(values),norm=upload(std::vector<double>(m)),ref_norm=upload(std::vector<double>(m));
    std::vector<double> row_scale(m),col_scale(n),expected_norm(m);
    for(int r=0;r<m;++r)row_scale[r]=1.0+(r%17)*0.013;
    for(int c=0;c<n;++c)col_scale[c]=1.0+(c%23)*0.017;
    auto rs=upload(row_scale),cs=upload(col_scale);
    {
        hprlp::RuizMatrixScaling plan(&A);
        for(int round=0;round<10;++round){
            for(int r=0;r<m;++r){double v=0;for(int k=ptr[r];k<ptr[r+1];++k)v=std::fmax(v,std::fabs(values[k]));expected_norm[r]=std::sqrt(v);if(expected_norm[r]<1e-15)expected_norm[r]=1.0;}
            plan.max_norm(norm);same("max norm / CPU",expected_norm,norm);
            if(m){
                if(format==0)CSR_A_row_norm_kernel<<<(m+255)/256,256>>>(m,A.rowPtr,A.colIndex,ref_values,ref_norm,99);
                else CSR_A_row_norm_kernel64<<<(m+255)/256,256>>>(m,A.rowPtr64,A.colIndex64,ref_values,ref_norm,99);
                same("max norm / original",expected_norm,ref_norm);
            }
            plan.divide_rows(rs);
            for(int r=0;r<m;++r)for(int k=ptr[r];k<ptr[r+1];++k)values[k]/=row_scale[r];
            same("row divide / CPU",values,A.value);
            plan.divide_columns(cs);
            for(size_t k=0;k<values.size();++k)values[k]/=col_scale[idx[k]];
            same("column divide / CPU",values,A.value);
            if(m){
                if(format==0){
                    mul_CSR_A_row_kernel<<<(m+255)/256,256>>>(m,A.rowPtr,A.colIndex,ref_values,rs,true);
                    mul_CSR_AT_row_kernel<<<(m+255)/256,256>>>(m,A.rowPtr,A.colIndex,ref_values,cs,true);
                }else{
                    mul_CSR_A_row_kernel64<<<(m+255)/256,256>>>(m,A.rowPtr64,A.colIndex64,ref_values,rs,true);
                    if(format==1)mul_CSR_AT_row_kernel64_mixed<<<(m+255)/256,256>>>(m,A.rowPtr64,A.colIndex,ref_values,cs,true);
                    else mul_CSR_AT_row_kernel64<<<(m+255)/256,256>>>(m,A.rowPtr64,A.colIndex64,ref_values,cs,true);
                }
                same("both divides / original",values,ref_values);
            }
        }
    }
    check(cudaDeviceSynchronize());
    for(void* p:{(void*)A.rowPtr,(void*)A.rowPtr64,(void*)A.colIndex,(void*)A.colIndex64,(void*)A.value,(void*)ref_values,(void*)norm,(void*)ref_norm,(void*)rs,(void*)cs})check(cudaFree(p));
    std::printf("PASS format=%d rows=%d nnz=%zu ten rounds bitwise equal\n",format,m,values.size());
}
int main(){
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess || devices==0)return 77;
    for(int format=0;format<3;++format){
        fixture(format,{});fixture(format,{0,0,0});fixture(format,{0,1,17,255,256});
        fixture(format,{0,1,255,256,257,1024,100001,257,7,65536});
        fixture(format,std::vector<int>(135,32769));
    }
    std::puts("PASS all 15 fixtures / 150 repeated rounds");return 0;
}
