extern "C" HPRQPStatus cc_gpu_require(const CCGPU *g,unsigned optional){
    if(!g)return HPRQP_STATUS_INVALID_ARGUMENT;
    unsigned allowed=CC_ORACLE_BOX_VALUE|CC_ORACLE_DIAGONAL_PROX|CC_ORACLE_TRANSLATED_CONES;
    return (optional & ~allowed)?HPRQP_STATUS_NOT_IMPLEMENTED:HPRQP_STATUS_OK;
}
extern "C" HPRQPStatus cc_gpu_shape(const CCGPU *g,size_t *n,size_t *m){
    if(!g||!n||!m)return HPRQP_STATUS_INVALID_ARGUMENT;
    *n=gd::maps::view(g).Q.ncol;*m=gd::maps::view(g).A.nrow;
    return HPRQP_STATUS_OK;
}
extern "C" HPRQPStatus cc_gpu_apply_Q(const CCGPU *g,const double *x,double *out){
    return g?gd::maps::multiply(gd::maps::view(g).Q,x,out):HPRQP_STATUS_INVALID_ARGUMENT;
}
extern "C" HPRQPStatus cc_gpu_apply_A(const CCGPU *g,const double *x,double *out){
    return g?gd::maps::multiply(gd::maps::view(g).A,x,out):HPRQP_STATUS_INVALID_ARGUMENT;
}
extern "C" HPRQPStatus cc_gpu_apply_AT(const CCGPU *g,const double *x,double *out){
    return g?gd::maps::multiply(gd::maps::view(g).AT,x,out):HPRQP_STATUS_INVALID_ARGUMENT;
}
extern "C" HPRQPStatus cc_gpu_prox_phi(const CCGPU *g,const double *v,double t,double *out){
    using namespace gd::maps;
    if(!g||!v||!out||!(t>0.)||!std::isfinite(t))return HPRQP_STATUS_INVALID_ARGUMENT;
    const auto &p=view(g);
    prox<<<gd::blocks(p.Q.ncol),T>>>(p,v,out);
    return cudaGetLastError()==cudaSuccess?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
}
extern "C" HPRQPStatus cc_gpu_project_K(const CCGPU *g,const double *v,double *out){
    using namespace gd::maps;
    if(!g)return HPRQP_STATUS_INVALID_ARGUMENT;
    const auto &p=view(g);
    if(!p.A.nrow)return HPRQP_STATUS_OK;
    if(!v||!out)return HPRQP_STATUS_INVALID_ARGUMENT;
    project_set<<<gd::blocks(row_groups(p)),T>>>(p,v,out);
    return cudaGetLastError()==cudaSuccess?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
}
extern "C" HPRQPStatus cc_gpu_phi_value(const CCGPU *g,const double *x,double *out){
    using namespace gd::maps;
    if(!g||!x||!out||x==out)return HPRQP_STATUS_INVALID_ARGUMENT;
    const auto &p=view(g);
    if(cudaMemsetAsync(out,0,sizeof(double))!=cudaSuccess)return HPRQP_STATUS_INVALID_ARGUMENT;
    box_value<<<gd::blocks(p.Q.ncol),T>>>(p,x,out);
    return cudaGetLastError()==cudaSuccess?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
}
extern "C" HPRQPStatus cc_gpu_sync(const CCGPU *g){
    return g&&cudaStreamSynchronize(0)==cudaSuccess?HPRQP_STATUS_OK:HPRQP_STATUS_INVALID_ARGUMENT;
}
