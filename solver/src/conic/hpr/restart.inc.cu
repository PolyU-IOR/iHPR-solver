struct Motion {
    double dx,dy,rx,ry;
    __device__ Motion operator()(Motion a,Motion b)const{
        return {a.dx+b.dx,a.dy+b.dy,a.rx+b.rx,a.ry+b.ry};
    }
};
__global__ void movement(Model p,Iterates s,Motion *tmp){
    int i=tid();
    Motion a{};
    if(i<p.N){
        double r=sq(s.point.r[i])/s.d[i],d=sq(s.anchor[i]-s.point.u[i])/s.d[i];
        if(i<p.n){a.dx=d;a.rx=r;}
        else{a.dy=d;a.ry=r;}
    }
    a=reduce(a);
    if(!threadIdx.x)tmp[blockIdx.x]=a;
}
__global__ void adapt(Control *c,const Motion *tmp,int n,int total){
    Motion a{};
    for(int i=threadIdx.x;i<n;i+=B)a=a(a,tmp[i]);
    a=reduce(a);
    if(threadIdx.x)return;
    auto& h=*c;
    double s=h.sigma,r=a.rx/s+a.ry*s;
    if(!h.base)h.initial=r;
    h.base+=period;
    bool reset=r<h.initial*.04 || (r<h.initial*.64 && r>h.last) || h.base>=min(8192,max(64,total/3));
    h.last=r;
    if(!reset)return;
    if(a.dx>0&&a.dy>0){
        double t=sqrt(a.dx/a.dy);
        double proposed=fmin(1e9,fmax(1e-9,sqrt(s*fmin(s*16,fmax(s/16,t)))));
        h.sigma=gd::adjusted(s,proposed,total);
    }
    h.base=0;
}
__global__ void restart(int n,Iterates s){
    int i=tid();if(i<n&&!s.control->base)s.u[i]=s.anchor[i]=s.point.u[i];
}
