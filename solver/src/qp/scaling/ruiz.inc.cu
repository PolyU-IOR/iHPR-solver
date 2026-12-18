__device__ double rescale(double d,double r){
    return r>0?project(d/sqrt(r),1.e-12,1.e12):d;
}
__device__ double max_weight(Mat a,size_t i,const double *w){
    double t=0;
    for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];j++)
        t=fmax(t,fabs(a.values[j])*w[a.col_ind[j]]);
    return t;
}
__device__ double mass(Mat a,size_t i,const double *w){
    double t=0;
    for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];j++)
        t=fma(fabs(a.values[j]),w[a.col_ind[j]],t);
    return t;
}
__global__ void init(Model p,Iterate s,double *v,double *u,double *ratio){
    size_t i=idx();
    if(i<p.Q.ncol){
        v[i]=1;
        s.origin.x[i]=s.current[i]=project(0,p.l[i],p.u[i]);
    }
    if(i<p.A.nrow){
        u[i]=1;
        s.origin.y[i]=s.y[i]=0.;
    }
    if(!i)*ratio=1.;
}
__global__ void ruiz(Model p,const double *v,const double *u,double *vn,double *un){
    size_t i=idx(),m=p.A.nrow-p.qc.cone_dim;
    if(i<p.Q.ncol){
        double r=fmax(max_weight(p.Q,i,v),max_weight(p.AT,i,u));
        vn[i]=rescale(v[i],v[i]*r);
    }
    if(i<m)un[i]=rescale(u[i],u[i]*max_weight(p.A,i,v));
    else if(i-m<p.num_row_cones){
        size_t b=p.row_cone_offsets[i-m],e=p.row_cone_offsets[i-m+1];
        double r=0;
        for(size_t k=b;k<e;k++)r=fmax(r,max_weight(p.A,k,v));
        double w=rescale(u[b],u[b]*r);
        for(size_t k=b;k<e;k++)un[k]=w;
    }
}
__global__ void setup(Model p,Metric d,const double *v,const double *u,int *bad){
    size_t i=idx(),m=p.A.nrow-p.qc.cone_dim;
    if(i<p.Q.ncol){
        double off=0,diag=0;
        for(size_t j=p.Q.row_ptr[i];j<p.Q.row_ptr[i+1];++j){
            size_t k=p.Q.col_ind[j];
            if(k==i)diag=p.Q.values[j];
            else off=fma(fabs(p.Q.values[j]),v[k],off);
        }
        d.diag[i]=diag;
        d.off[i]=off/(safety*v[i]);
        d.mass[i]=mass(p.AT,i,u)/(safety*v[i]);
        if(!isfinite(d.off[i]+d.mass[i]+diag))atomicExch(bad,1);
    }
    if(i<m)d.row[i]=safety/fmax(floor_mass,mass(p.A,i,v)/u[i]);
    else if(i-m<p.num_row_cones){
        size_t b=p.row_cone_offsets[i-m],e=p.row_cone_offsets[i-m+1];
        double r=0;
        for(size_t k=b;k<e;k++)r=fmax(r,mass(p.A,k,v));
        d.row[i]=safety/fmax(floor_mass,r/u[b]);
    }
    if(i<m+p.num_row_cones && !(isfinite(d.row[i]) && d.row[i]>0.))atomicExch(bad,1);
}
