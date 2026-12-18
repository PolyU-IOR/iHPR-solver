__global__ void unit(int n,double *x){int j=tid();if(j<n)x[j]=1;}
__device__ inline double component(const double *v,const Group& g,int j){
    if(j>=2||g.kind!=Rotated)return v[g.start+j];
    return (v[g.start]+(j?-v[g.start+1]:v[g.start+1]))*hroot;
}
__device__ inline void rotate(double *v,Group g){
    if(g.kind==Rotated){
        double a=v[g.start],b=v[g.start+1];
        v[g.start]=(a+b)*hroot;v[g.start+1]=(a-b)*hroot;
    }
}
// One lane per short cone, one CTA per long cone.
constexpr int tiled=32;
template<bool tile> struct Team {
    static constexpr int stride=tile?B:1;
    int lane;
    __device__ Team():lane(tile?threadIdx.x:0){}
    __device__ void sync()const{if constexpr(tile)__syncthreads();}
    struct Join {
        bool maximum,upward;
        __device__ double operator()(double a,double b)const{return maximum?fmax(a,b):upward?__dadd_ru(a,b):a+b;}
    };
    __device__ double sum(double x,bool maximum=false,bool upward=false)const{
        if constexpr(tile){
            using Sum=cub::BlockReduce<double,B>;
            __shared__ typename Sum::TempStorage tmp;
            __shared__ double result;
            x=Sum(tmp).Reduce(x,Join{maximum,upward});
            if(!lane)result=x;
            sync();x=result;sync();
        }
        return x;
    }
    __device__ void finish(Group g,double *x)const{
        sync();
        if(!lane)rotate(x,g);
        sync();
    }
    template<class Metric> __device__ void transform(Group g,Metric h,const double *x,double *y,bool inverse)const{
        int i=g.start;
        double scale=sqrt(h.d[i]);
        if(inverse)scale=1./scale;
        if(g.kind<Lorentz){y[i]=scale*x[i];return;}
        double a=component(x,g,0),b=component(h.f,g,0),r=0.;
        for(int j=1+lane;j<g.size;j+=stride)
            r+=component(x,g,j)*component(h.f,g,j);
        r=sum(r);
        double sign=inverse?-1.:1.;
        if(!lane)y[i]=(a*b+sign*r)*scale;
        for(int j=1+lane;j<g.size;j+=stride)
            y[i+j]=(component(x,g,j)+component(h.f,g,j)*(sign*a+r/(1+b)))*scale;
        finish(g,y);
    }
};
