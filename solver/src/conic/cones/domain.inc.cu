struct Projection {
    double head,tail;
    __device__ Projection(double a,double r2){
        double r=sqrt(r2);
        if(a>=r){head=a;tail=1.;}
        else if(a<=-r){head=tail=0.;}
        else {head=.5*(a+r);tail=head/r;}
    }
};
// Evaluate the primal indicator and both dual supports on their domains.
// Only the copy held by Audit is changed. HPR keeps its original state.
template<bool tile>
__global__ void close_domain(Model p,const double *src,double *dst,bool dual){
    int k=tile?p.large[blockIdx.x]:tid();
    if(k>=p.ng)return;
    Group g=p.g[k];
    int i=g.start;
    if((dual&&i>=p.n)||(!tile&&g.size>tiled))return;
    if(g.kind==Lorentz&&g.size==1)g.kind=Positive;
    if(g.kind<Lorentz){
        int kind=dual&&g.kind<Positive?Free+Zero-g.kind:g.kind;
        double v=src[i];
        dst[i]=kind==Zero?0.:kind==Free?v:kind==Positive?fmax(v,0.):fmin(v,0.);
        return;
    }
    Team<tile> team;
    double a=component(src,g,0),b=component(src,g,1),t=0.;
    for(int j=1+team.lane;j<g.size;j+=team.stride)t+=sq(component(src,g,j));
    Projection z(a,team.sum(t));
    // Reading the two rotated coordinates precedes either in-place write.
    team.sync();
    if(!team.lane){dst[i]=z.head;dst[i+1]=b*z.tail;}
    t=0.;
    for(int j=2+team.lane;j<g.size;j+=team.stride){
        double v=dst[i+j]=src[i+j]*z.tail;
        t=__dadd_ru(t,__dmul_ru(v,v));
    }
    if(!team.lane&&g.kind==Lorentz){
        double v=dst[i+1];
        t=__dadd_ru(t,__dmul_ru(v,v));
    }
    t=team.sum(t,false,true);
    if(team.lane)return;
    if(g.kind==Lorentz){
        dst[i]=fmax(dst[i],__dsqrt_ru(t));
    }else{
        rotate(dst,g);
        int h=i+(dst[i+1]>dst[i]),l=h==i?i+1:i;
        dst[h]=fmax(0.,dst[h]);
        dst[l]=fmax(0.,dst[l]);
        // Enclose the squared norm. Change only the smaller axis unless both vanish.
        t=__dmul_ru(.5,t);
        if(dst[h]>0.)dst[l]=fmax(dst[l],__ddiv_ru(t,dst[h]));
        else dst[h]=dst[l]=__dsqrt_ru(t);
    }
}

