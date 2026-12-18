struct Maxima {unsigned long long a,at,q;};
struct Metric {
    double sigma,alpha,inv_beta,rho,gamma,eta;
    double *block,*scale,*row;
    __device__ double step(size_t j)const{return block?block[j]:inv_beta;}
    __device__ double penalty(size_t j)const{return scale?scale[j]:sigma;}
    __device__ double curvature(size_t i)const{return row?row[i]:alpha;}
};
__device__ double abs_sum(Mat a,size_t i){
    double t=0.;
    if(i<a.nrow)for(size_t j=a.row_ptr[i];j<a.row_ptr[i+1];++j)t=__dadd_ru(t,fabs(a.values[j]));
    return t;
}
__device__ void record_max(unsigned long long *dst,double v){
    for(int s=16;s;s/=2)v=fmax(v,__shfl_down_sync(0xffffffffu,v,s));
    if((threadIdx.x&31)==0)atomicMax(dst,static_cast<unsigned long long>(__double_as_longlong(v)));
}
// A singleton diagonal entry is a reducing subspace for a symmetric Q.
// Never use independent step sizes across a nonzero off-diagonal.
__device__ bool isolated(Mat q,size_t j){
    if(j>=q.nrow)return false;
    size_t i=q.row_ptr[j];
    return q.row_ptr[j+1]==i+1 && q.col_ind[i]==j;
}
__global__ void norm_bound(Model p,Maxima *high,bool block,double sigma,
                           double *scale,double *mass,int *bad){
    size_t j=idx();
    // A small global density may hide a dense row or column. Record
    // these work imbalances during the existing majorization pass.
    auto long_row=[&](Mat a){return j<a.nrow&&a.row_ptr[j+1]-a.row_ptr[j]>=512;};
    if(scale){
        int bits=2*int(j<p.A.nrow-p.qc.cone_dim&&long_row(p.A))+
                 4*int(long_row(p.AT))+8*int(long_row(p.Q));
        if(bits)atomicOr(bad+1,bits);
    }
    double col=abs_sum(p.AT,j),q=abs_sum(p.Q,j);
    if(scale && j<p.Q.ncol){
        if(p.Q.nnz&&p.Q.row_ptr[j]!=p.Q.row_ptr[j+1]&&!isolated(p.Q,j))atomicOr(bad+1,1);
        // D includes sigma. Bound the scaled Q via Q <= diag(|Q| 1).
        double den=fmax(q,col);
        double d=scale[j]=den>0.?__ddiv_rd(sigma,den):sigma;
        if(!(d>0.)||!isfinite(d)||!isfinite(den))atomicExch(bad,1);
        // On an isolated coordinate D-DQ H_W^{-1}QD = d/(1+d*q).
        double u=isolated(p.Q,j)?
            __ddiv_ru(d,__dadd_rd(1.,__dmul_rd(d,p.Q.values[p.Q.row_ptr[j]]))):d;
        mass[j]=__dmul_ru(u,col);
        q=__dmul_ru(q,d);
    }
    record_max(&high->a,abs_sum(p.A,idx()));
    record_max(&high->at,col);
    record_max(&high->q,block && isolated(p.Q,j)?0.:q);
}
__device__ double enlarge(double v){return v>0?__dmul_ru(1.05,v):1.;}
// diag(|A| D |A|' 1) dominates A D A'. Keep each cone isotropic.
__global__ void row_bounds(Model p,const double *mass,double *row,int *bad){
    const size_t i=idx(),linear=p.A.nrow-p.qc.cone_dim;
    if(i>=linear+p.num_row_cones)return;
    const size_t first=i<linear?i:p.row_cone_offsets[i-linear];
    const size_t end=i<linear?i+1:p.row_cone_offsets[i-linear+1];
    double peak=0.;
    for(size_t r=first;r<end;r++){
        double sum=0.;
        for(size_t t=p.A.row_ptr[r];t<p.A.row_ptr[r+1];t++)
            sum=__dadd_ru(sum,__dmul_ru(fabs(p.A.values[t]),mass[p.A.col_ind[t]]));
        peak=fmax(peak,sum);
    }
    double value=enlarge(peak);
    if(!isfinite(value))atomicExch(bad,1);
    for(size_t r=first;r<end;r++)row[r]=value;
}
__device__ double inverse_step(double s,double q){
    return 1./__dadd_ru(1.,__dmul_ru(s,q));
}
__global__ void weights(const Maxima *high,CCMethod method,bool sweep,double sigma,
                        double *block,double *scale,double *row,Metric *out,int *bad){
    double a=__dmul_ru(__longlong_as_double(high->a),__longlong_as_double(high->at));
    double q=__longlong_as_double(high->q);
    auto sa=__dmul_ru(sigma,a);
    Metric h{};
    h.sigma=sigma;
    h.alpha=scale?1.:enlarge(method==CC_MAP_D1?__dmul_ru(2.,sa):sa);
    h.rho=method==CC_MAP_P1?enlarge(__dadd_ru(q,sa)):1.;
    h.eta=.05*sigma;
    h.block=block;h.scale=scale;h.row=row;
    // On Range(Q), H=beta Q. Solving H d=Q r requires only the
    // representative d=r/beta, since Q annihilates its null component.
    double coefficient=scale?1.:(sweep?sigma:__dmul_ru(2.,sigma));
    h.inv_beta=method==CC_MAP_P1?1.:inverse_step(coefficient,q);
    h.gamma=method==CC_MAP_D2?__dmul_ru(2.1,sigma):sigma+h.eta;
    if(!(h.inv_beta>0.)||!isfinite(h.gamma)||!isfinite(h.alpha)||!isfinite(h.rho)||
       !(h.eta>0.)||!(h.gamma>sigma))*bad=1;
    *out=h;
}
__global__ void block_steps(Mat q,Metric *h,int *bad){
    size_t j=idx();
    if(j>=q.nrow)return;
    double t=isolated(q,j)?inverse_step(h->penalty(j),q.values[q.row_ptr[j]]):h->inv_beta;
    if(!(t>0.)||!isfinite(t))atomicExch(bad,1);
    h->block[j]=t;
}
