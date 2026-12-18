__global__ void product(Mat a,const double *x,double *y){
    size_t i=idx();
    if(i<a.nrow)y[i]=dot(a,i,x);
}
__global__ void wide_product(Mat a,const double *x,double *y){
    size_t i=idx()/32;
    if(i>=a.nrow)return;
    double v=warp_dot(a,i,x,false);
    if(!(threadIdx.x&31))y[i]=v;
}
__global__ void prox(Model p,const double *v,double *out){
    auto j=idx();
    if(j<p.Q.ncol)out[j]=project(v[j],p.l[j],p.u[j]);
}
__global__ void box_value(Model p,const double *x,double *out){
    auto j=idx();
    if(j<p.Q.ncol && !(isfinite(x[j]) && x[j]>=p.l[j] && x[j]<=p.u[j]))
        atomicExch(reinterpret_cast<unsigned long long*>(out),
                   static_cast<unsigned long long>(__double_as_longlong(CUDART_INF)));
}
__global__ void project_set(Model p,const double *v,double *out){
    auto i=idx(),linear=p.A.nrow-p.qc.cone_dim;
    if(i<linear){out[i]=project(v[i],p.AL[i],p.AU[i]);return;}
    size_t k=i-linear;
    if(k>=p.num_row_cones)return;
    const auto b=p.row_cone_offsets[k],e=p.row_cone_offsets[k+1];
    double peak=0.,ssq=0.;
    const double h=v[b]-p.soc_rhs[b];
    for(size_t t=b+1;t<e;t++)peak=fmax(peak,fabs(v[t]-p.soc_rhs[t]));
    if(peak>0.)for(size_t t=b+1;t<e;t++){
        double u=(v[t]-p.soc_rhs[t])/peak;
        ssq=fma(u,u,ssq);
    }
    const double r=peak*sqrt(ssq);
    if(r<=h){
        for(size_t t=b;t<e;t++)out[t]=v[t];
    }else if(r<=-h){
        for(size_t t=b;t<e;t++)out[t]=p.soc_rhs[t];
    }else{
        double z=.5*h+.5*r;
        out[b]=z+p.soc_rhs[b];
        for(size_t t=b+1;t<e;t++)out[t]=fma(z/r,v[t]-p.soc_rhs[t],p.soc_rhs[t]);
    }
}
int row_groups(Model p){return int(p.A.nrow-p.qc.cone_dim+p.num_row_cones);}

