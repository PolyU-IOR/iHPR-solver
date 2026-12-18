__device__ inline int tid(){return int(blockIdx.x*blockDim.x+threadIdx.x);}
__device__ inline double sq(double v){return v*v;}
__device__ inline double norminf(double a,double b){return fmax(fabs(a),fabs(b));}
__device__ inline void maxpos(double *a,double v){
    atomicMax(reinterpret_cast<unsigned long long*>(a),__double_as_longlong(fabs(v)));
}
template<class T> T *copy(Pool& pool,const std::vector<T>& v){return pool.upload(v.data(),v.size());}
