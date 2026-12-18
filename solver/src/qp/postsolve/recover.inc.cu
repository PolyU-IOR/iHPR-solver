__device__ double sign_domain(double value,double l,double u){
    if(value>0 && !isfinite(l))return 0;
    if(value<0 && !isfinite(u))return 0;
    return value;
}
// A rounded-to-nearest cone norm may incorrectly admit an infeasible dual.
// The upward-rounded scaled computation guarantees a finite support direction.
__device__ double upper_tail(const double *y,size_t b,size_t e){
    double peak=0;
    for(size_t j=b+1;j<e;j++)peak=fmax(peak,fabs(y[j]));
    if(!peak)return 0;
    double s=0;
    for(size_t j=b+1;j<e;j++){
        double u=__ddiv_ru(fabs(y[j]),peak);
        s=__dadd_ru(s,__dmul_ru(u,u));
    }
    return __dmul_ru(peak,__dsqrt_ru(s));
}
__global__ void recover(Model p,Point a,double *delta,int *bad){
    size_t i=idx(),linear=p.A.nrow-p.qc.cone_dim;
    double v=0;
    if(i<p.Q.ncol){
        change(a.x[i],project(a.x[i],p.l[i],p.u[i]),v,bad);
        change(a.z[i],sign_domain(a.z[i],p.l[i],p.u[i]),v,bad);
    }
    if(i<linear)change(a.y[i],sign_domain(a.y[i],p.AL[i],p.AU[i]),v,bad);
    else if(i-linear<p.num_row_cones){
        size_t b=p.row_cone_offsets[i-linear],e=p.row_cone_offsets[i-linear+1];
        for(size_t k=b;k<e;k++)if(!isfinite(a.y[k]))atomicExch(bad,1);
        double r=upper_tail(a.y,b,e);
        if(a.y[b]<r)change(a.y[b],r,v,bad);
    }
    if(i<p.Q.ncol||i<linear+p.num_row_cones)delta[i]=v;
}
