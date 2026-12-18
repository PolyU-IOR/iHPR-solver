__global__ void metric(Model p,double *d){
    int b=p.row();if(b>=p.ng)return;
    Group g=p.g[b];
    double high=0;
    for(int j=g.start;j<g.start+g.size;++j){
        double r=0;
        for(int k=p.ptr[j]+p.lane();k<p.ptr[j+1];k+=p.wide?32:1)
            r+=fabs(p.val[k]);
        if(p.wide)for(int e=16;e;e/=2)r+=__shfl_down_sync(0xffffffff,r,e);
        high=fmax(high,r);
    }
    if(!p.lane())for(int i=g.start;i<g.start+g.size;++i)d[i]=high>0?.999/high:1.;
}
