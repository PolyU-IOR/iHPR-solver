template<bool tile> __device__ double defect(Team<tile> team,Group g,const double *v,bool dual){
    int kind=g.kind;
    if(dual&&kind<Positive)kind=Free+Zero-kind;
    double a=component(v,g,0);
    if(kind==Free)return 0;
    if(kind==Zero)return fabs(a);
    if(kind< Lorentz)return fmax(0.,kind==Negative?a:-a);
    double r2=0,vmax=fabs(v[g.start]),tail=0;
    for(int j=1+team.lane;j<g.size;j+=team.stride){
        r2+=sq(component(v,g,j));vmax=fmax(vmax,fabs(v[g.start+j]));
        if(j>=2)tail=fmax(tail,fabs(v[g.start+j]));
    }
    double r=sqrt(team.sum(r2));
    if(a>=r)return 0;
    if(a<=-r)return team.sum(vmax,true);
    double h=(r-a)*.5;
    return g.kind==Rotated?h*fmax(hroot*(1+fabs(component(v,g,1))/r),team.sum(tail,true)/r):h;
}
struct Summary {
    double cost,row,variable,stationarity,dual,comp,p,d,ps,ds;
    int bad;
    __device__ Summary operator()(Summary a,Summary b)const{
        return {fmax(a.cost,b.cost),fmax(a.row,b.row),fmax(a.variable,b.variable),
            fmax(a.stationarity,b.stationarity),fmax(a.dual,b.dual),fmax(a.comp,b.comp),
            a.p+b.p,a.d+b.d,fmax(a.ps,b.ps),fmax(a.ds,b.ds),a.bad|b.bad};
    }
};
template<class T> __device__ T reduce(T local){
    using R=cub::BlockReduce<T,B>;
    __shared__ typename R::TempStorage st;
    return R(st).Reduce(local,T{});
}
template<bool tile> __global__ void inspect(Model p,const double *u,const double *v,const double *f,Summary *partials){
    Summary a{};
    int k=tile?p.large[blockIdx.x]:tid();
    if(k<p.ng&&(tile||p.g[k].size<=tiled)){
        Team<tile> team;
        Group g=p.g[k];
        bool x=g.start<p.n;
        auto w=x?v:f;
        double dot=0,zmax=0;
        for(int i=g.start+team.lane;i<g.start+g.size;i+=team.stride){
            double q=p.q[i]*p.vs[i];
            a.bad|=!isfinite(u[i])||!isfinite(v[i])||!isfinite(f[i])||!isfinite(q);
            dot=fma(u[i],w[i],dot);
            zmax=fmax(zmax,fabs(x?v[i]:u[i]));
            double scale=norminf(q,f[i]-q);
            if(x){
                a.p=fma(q,u[i],a.p);a.ds=fmax(a.ds,scale);
                a.stationarity=fmax(a.stationarity,fabs(f[i]-v[i]));
            }else{
                a.d=fma(-q,u[i],a.d);a.ps=fmax(a.ps,scale);
            }
        }
        zmax=team.sum(zmax,true);
        dot=team.sum(dot);
        if(x)a.variable=defect(team,g,u,false);else a.row=defect(team,g,f,true);
        a.dual=defect(team,g,x?v:u,x)/(1+zmax);
        a.comp=fabs(dot);
        a.bad|=!isfinite(dot)||!isfinite(a.p)||!isfinite(a.d);
    }
    Summary total=reduce(a);
    if(!threadIdx.x)partials[blockIdx.x]=total;
}
__global__ void finish_check(Model p,const Summary *blocks,int n,Result *out){
    Summary a{};
    for(int i=threadIdx.x;i<n;i+=B)a=a(a,blocks[i]);
    a=reduce(a);
    if(threadIdx.x)return;
    // The common constant is for display only. Even subtracting the
    // shifted objectives could erase a small gap on a large offset.
    double v=a.p+p.offset,w=a.d+p.offset,scale=1+norminf(a.p,a.d);
    double rp=a.row/(1+a.ps);
    double rd=a.stationarity/(1+a.ds),rg=fabs(a.p-a.d)/scale,rc=a.comp/scale;
    double score=fmax(fmax(rp,rd),rg);
    int bad=a.bad||!isfinite(v)||!isfinite(w)||!isfinite(scale)||!isfinite(a.ps)||
            !isfinite(a.ds)||!isfinite(rp)||!isfinite(rd)||!isfinite(rg);
    *out={rp,rd,a.dual,rc,rg,score,p.sense*v,p.sense*w,bad,false,a.row,a.stationarity};
}
