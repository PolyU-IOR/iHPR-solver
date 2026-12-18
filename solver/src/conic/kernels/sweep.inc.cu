template<bool x,bool check>
__global__ void sweep(Model p,Iterates s,int base,int count,int k){
    int b=p.row();if(b>=count)return;
    Group g=p.g[base+b];if(g.size>short_limit)return;
    double step=s.step(g.start,p.n),theta=1./(s.control->base+k+2.);
    double a[short_limit]{};
    const double *input=x?s.u:s.ref;
    #pragma unroll
    for(int j=0;j<short_limit;++j)if(j<g.size){
        int i=g.start+j;
        double f=p.q[i]+(x?-1:1)*p.mul(i,input);
        a[j]=fma(-step,f,s.u[i]);
    }
    if(p.lane())return;
    if(g.kind<Lorentz){
        double w=g.kind==Free?a[0]:g.kind==Zero?0.:g.kind==Positive?fmax(a[0],0.):fmin(a[0],0.);
        s.advance<check>(g.start,a[0],w,step,theta);
        return;
    }
    double v[short_limit];
    #pragma unroll
    for(int j=0;j<short_limit;++j)v[j]=a[j];
    Group local{0,g.size,g.kind};
    rotate(v,local);
    Projection project(v[0],sq(v[1])+sq(v[2])+sq(v[3]));
    v[0]=project.head;
    #pragma unroll
    for(int j=1;j<short_limit;++j)v[j]*=project.tail;
    rotate(v,local);
    #pragma unroll
    for(int j=0;j<short_limit;++j)if(j<g.size)
        s.advance<check>(g.start+j,a[j],v[j],step,theta);
}
template<bool x,bool check>
__global__ void long_sweep(Model p,Iterates s,const int *which,int k){
    Group g=p.g[which[blockIdx.x]];
    double step=s.step(g.start,p.n),theta=1./(s.control->base+k+2.);
    const double *input=x?s.u:s.ref;
    int lane=threadIdx.x;
    for(int j=p.wide?lane/32:lane;j<g.size;j+=p.wide?B/32:B){
        int i=g.start+j;
        double f=p.q[i]+(x?-1:1)*p.mul(i,input);
        if(!p.lane())s.scratch[i]=fma(-step,f,s.u[i]);
    }
    __syncthreads();
    double r=0;
    for(int j=1+lane;j<g.size;j+=B)r+=sq(component(s.scratch,g,j));
    using Sum=cub::BlockReduce<double,B>;
    __shared__ typename Sum::TempStorage tmp;
    __shared__ double head,scale;
    r=Sum(tmp).Sum(r);
    if(!lane){
        Projection proj(component(s.scratch,g,0),r);
        head=proj.head;scale=proj.tail;
    }
    __syncthreads();
    for(int j=lane;j<g.size;j+=B){
        int i=g.start+j;
        double a=s.scratch[i],w=j?a*scale:head;
        if(j<2&&g.kind==Rotated)w=hroot*(head+(j?-1.:1.)*component(s.scratch,g,1)*scale);
        s.advance<check>(i,a,w,step,theta);
    }
}
