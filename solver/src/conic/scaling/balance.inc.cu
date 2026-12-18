template<bool tile> __global__ void balance(Model p,const double *d,double *next){
    int b=tile?p.large[blockIdx.x]:p.row();if(b>=p.ng)return;
    Group g=p.g[b];if(!tile&&g.size>tiled)return;
    Team<tile> team;
    int lane=tile?team.lane:p.lane(),stride=tile?B:(p.wide?32:1);
    double r=0;
    for(int k=p.ptr[g.start]+lane;k<p.ptr[g.start+g.size];k+=stride)
        r=fmax(r,fabs(p.val[k])*d[p.col[k]]);
    if(tile)r=team.sum(r,true);
    else if(p.wide){
        for(int j=16;j;j/=2)r=fmax(r,__shfl_down_sync(0xffffffff,r,j));
        if(lane)return;
    }
    double a=d[g.start];
    double v=r>0?fmin(1e8,fmax(1e-8,sqrt(a/r))):a;
    for(int i=g.start+team.lane;i<g.start+g.size;i+=team.stride)next[i]=v;
}
__global__ void scale_coefficients(Model p,double *d,double *norms){
    int i=p.row();if(i>=p.N)return;
    if(!p.lane())maxpos(norms+(i<p.n),fabs(p.q[i]*d[i]));
    for(int k=p.ptr[i]+p.lane();k<p.ptr[i+1];k+=p.wide?32:1)
        p.val[k]*=d[i]*d[p.col[k]];
}
struct Power {
    double primal,dual;
    __device__ Power operator()(Power a,Power b)const{
        return {a.primal+b.primal,a.dual+b.dual};
    }
};
template<class T> __device__ T reduce(T local);
__global__ void measure(Model p,State s,Power *partial){
    int i=tid();
    Power v{};
    if(i<p.N){
        double u=s.u?s.u[i]:0.,w=s.v?s.v[i]:p.q[i]*p.us[i];
        v=i<p.n?Power{sq(u),sq(w)}:Power{sq(w),sq(u)};
    }
    v=reduce(v);
    if(!threadIdx.x)partial[blockIdx.x]=v;
}
__global__ void balance_power(Model p,const Power *partial,int n,Power *out,int mode){
    Power v{};
    for(int i=threadIdx.x;i<n;i+=B)v=v(v,partial[i]);
    v=reduce(v);
    if(threadIdx.x)return;
    if(mode==1){
        v.primal/=max(1,p.N-p.n);
        v.dual/=max(1,p.n);
    }
    *out={sqrt(v.primal),sqrt(v.dual)};
}
struct Energy {
    Power *out,*tmp;
    explicit Energy(Model p,Pool& mem):out(mem.alloc<Power>(1)),tmp(mem.alloc<Power>(blocks(p.N))){}
    void operator()(Model p,State s,int mode=0){
        int n=blocks(p.N);
        measure<<<n,B>>>(p,s,tmp);
        balance_power<<<1,B>>>(p,tmp,n,out,mode);
    }
};
__device__ double binary_unit(double a){
    return exp2(nearbyint(log2(a)));
}
__global__ void binary_units(int n,double *x){int i=tid();if(i<n)x[i]=binary_unit(x[i]);}
__global__ void scale_vectors(Model p,const double *norms,const Power *energy,int mode,bool binary){
    int i=tid();if(i>=p.N)return;
    double scale=p.us[i],a=norms[0],b=norms[1];
    if(mode){a=energy->primal;b=energy->dual;}
    a=(mode?a>0:a>1)?a:1.;
    b=(mode?b>0:b>1)?b:1.;
    if(binary){a=binary_unit(a);b=binary_unit(b);}
    double x=i<p.n?a:b,y=i<p.n?b:a;
    if(p.quadratic&&i<p.n)for(int j=p.ptr[i];j<p.ptr[i+1];++j)
        if(p.col[j]<p.n)p.val[j]*=a/b;
    p.us[i]=scale*x;p.vs[i]=y/scale;p.q[i]*=scale/y;
}
