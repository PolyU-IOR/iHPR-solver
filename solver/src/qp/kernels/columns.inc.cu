__device__ __forceinline__ void publish_col(Model p,Iterate s,Metric d,Point out,int k,bool last,int *bad,size_t j,double g){
    const double x=s.current[j];
    double mass=fmax(floor_mass,d.off[j]+(*d.ratio)*d.mass[j]);
    double den=mass+d.diag[j];
    double raw=fma(mass,x,g)/den;
    double xb=project(raw,p.l[j],p.u[j]),xr=2*xb-x;
    s.reflected[j]=xr;
    if(last){
        out.x[j]=xb;out.z[j]=den*(xb-raw);
    }else{
        double a=1./(k+2.);
        s.next[j]=fma(a,s.origin.x[j],(1-a)*xr);
    }
    if(!(den>0. && isfinite(den) && isfinite(raw) && isfinite(xr)))atomicExch(bad,1);
}
__global__ void cols(Model p,Iterate s,Metric d,Point out,int k,bool last,int *bad){
    size_t j=idx();
    if(j>=p.Q.ncol)return;
    double off=0;
    for(size_t t=p.Q.row_ptr[j];t<p.Q.row_ptr[j+1];t++){
        size_t l=p.Q.col_ind[t];
        if(l!=j)off=fma(p.Q.values[t],s.current[l],off);
    }
    double g=dot(p.AT,j,s.y)-p.c[j]-off;
    publish_col(p,s,d,out,k,last,bad,j,g);
}
__global__ void wide_cols(Model p,Iterate s,Metric d,Point out,int k,bool last,int *bad){
    const size_t j=idx()/32;
    if(j>=p.Q.ncol)return;
    const double off=warp_dot(p.Q,j,s.current,true);
    const double aty=warp_dot(p.AT,j,s.y,false);
    if(!(threadIdx.x&31))publish_col(p,s,d,out,k,last,bad,j,aty-p.c[j]-off);
}
