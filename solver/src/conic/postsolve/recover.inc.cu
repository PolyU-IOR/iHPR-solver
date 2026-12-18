// Full output recovers the original point. Otherwise form the next HPR right hand side.
template<bool full,bool tile> __global__ void evaluate(Model p,State s,State out){
    int i=tile?p.hubs[blockIdx.x]:p.row();if(i>=p.N)return;
    if(!tile&&p.nhubs&&p.ptr[i+1]-p.ptr[i]>=large_row)return;
    if(p.compensate){
        if(tile?threadIdx.x:p.lane())return;
        double high=p.q[i],low=0;
        for(int k=p.ptr[i];k<p.ptr[i+1];++k){
            double a=p.sign(i)*p.val[k],x=s.u[p.col[k]],y=__dmul_rn(a,x);
            double sum=high+y;
            low+=fma(a,x,-y)+(fabs(high)>=fabs(y)?(high-sum)+y:(y-sum)+high);
            high=sum;
        }
        if constexpr(full)out.r[i]=high+low;
        else if(p.g[p.group[i]].kind==Zero){s.v[i]=high+low;s.r[i]=0.;}
        else s.r[i]=(high-s.v[i])+low;
        return;
    }
    double r=0;
    if constexpr(tile){
        for(int k=p.ptr[i]+threadIdx.x;k<p.ptr[i+1];k+=B)
            r=fma(p.val[k],s.u[p.col[k]],r);
        r=Team<true>().sum(r);
        if(threadIdx.x)return;
    }else{
        r=p.mul(i,s.u);if(p.lane())return;
    }
    double t=p.q[i]+p.sign(i)*r;
    if constexpr(full){
        out.u[i]=s.u[i]*p.us[i];
        out.r[i]=t*p.vs[i];
        out.v[i]=s.v?s.v[i]*p.vs[i]:out.r[i];
    }else{
        if(p.g[p.group[i]].kind==Zero)s.v[i]=t;
        double value=t-s.v[i];
        if(out.r)out.r[i]=-p.sign(i)*value;
        else s.r[i]=value;
    }
}
template<bool full=false> void residual(Model p,State s,State out={}){
    evaluate<full,false><<<p.grid(p.N),B>>>(p,s,out);
    if(p.nhubs)evaluate<full,true><<<p.nhubs,B>>>(p,s,out);
}
