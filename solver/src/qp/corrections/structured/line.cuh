#pragma once
#include "../../hpr/interval_hpr.cuh"

namespace gd::reduced {
// M and B have row-dependent diagonals. At either endpoint the unused
// outer element stores the second inward coupling, eliminated in the LU.
struct Row { double l,d,r; };
struct Pair { Row a,b; };
struct Line {
    int S,T;
    Pair *rows;
    double *lower,*inv,*upper;
    __device__ void select(){
        int k=blockIdx.x*S;
        rows+=k;lower+=k;inv+=k;upper+=k;
    }
    __device__ double ratio(int j)const{
        return j?rows[S-1].a.r/rows[S-2].a.l:rows[0].a.l/rows[1].a.r;
    }
};
__global__ void factor(Line g,int *bad){
    g.select();
    const int N=g.S-1;
    double gl=g.ratio(0),gr=g.ratio(N);
    for(int j=0;j<=N;++j){
        auto a=g.rows[j].a;
        if(!j){a.d-=gl*g.rows[1].a.l;a.r-=gl*g.rows[1].a.d;}
        if(j==N){a.d-=gr*g.rows[N-1].a.r;a.l-=gr*g.rows[N-1].a.d;}
        g.upper[j]=j<N?a.r:0.;
        g.lower[j]=j?a.l*g.inv[j-1]:0.;
        g.inv[j]=1./(a.d-(j?g.lower[j]*g.upper[j-1]:0.));
        if(!isfinite(g.inv[j]))reject(bad);
    }
}
// Parallel affine substitution, including inactive lanes at warp edges.
__device__ double scan(double *src,int n,int j,int dir,double y,double a){
    double *dst=src+2*n;
    for(int step=1;step<n;step*=2){
        if(j<n){src[j]=y;src[n+j]=a;}
        __syncthreads();
        int i=j-step*dir;
        if(j<n&&i>=0&&i<n){y=fma(a,src[i],y);a*=src[n+i];}
        double *p=dst;dst=src;src=p;
    }
    __syncthreads();
    return y;
}
// A null forcing denotes an impulse. Its trajectory, reversed in time,
// is the terminal response to each possible control time.
__global__ void __launch_bounds__(1024) propagate(Line g,const double *f,const double *h,
                                       const double *u,double *out,int *bad){
    extern __shared__ double shared[];
    g.select();out+=blockIdx.x*g.S*g.T;
    int j=threadIdx.x,n=g.S,N=n-1;
    double *v=shared+4*n;
    int i=!j?1:j==N?N-1:j;
    Row b=i<N?g.rows[i].b:Row{};
    double d=j<n?g.inv[j]:0.,l=j<n?-g.lower[j]:0.,r=j<n?-g.upper[j]*d:0.;
    double ratio=(!j||j==N)?g.ratio(j):0.;
    if(j<n)v[j]=0.;
    __syncthreads();
    for(int t=0;t<g.T;++t){
        double y=0.;
        if(j<n){
            y=(f?f[t*n+i]:0.)-b.d*v[i]-b.l*v[i-1]-b.r*v[i+1];
            if(!j||j==N)y=(f?f[t*n+j]:0.)-ratio*y;
            if(j==N)y+=u?(h?h[t]:1.)*u[t*gridDim.x+blockIdx.x]:!f?double(!t):0.;
        }
        y=scan(shared,n,j,1,y,l);
        y=scan(shared,n,j,-1,d*y,r);
        if(j<n){
            out[(f||u?t:g.T-1-t)*n+j]=v[j]=y;
            if(!isfinite(y))reject(bad);
        }
        __syncthreads();
    }
}
// Solve the full transposed time system, reversing the boundary row operations.
__global__ void __launch_bounds__(1024) transpose(Line g,const double *terminal,double *out,int *bad,const double *edge){
    g.select();out+=blockIdx.x*g.S*g.T;terminal+=blockIdx.x*g.S;
    extern __shared__ double shared[];
    int j=threadIdx.x,n=g.S,N=n-1;
    double *v=shared+4*n;
    double d=j<n?g.inv[j]:0.,l=j&&j<n?-g.upper[j-1]*d:0.,r=j<N?-g.lower[j+1]:0.;
    double rhs=j<n?terminal[j]:0.;
    const double b0=j&&j<N?g.rows[j].b.d:0.;
    const double bm=j>1&&j<n?g.rows[j-1].b.r:0.,bp=j<N-1?g.rows[j+1].b.l:0.;
    for(int t=g.T-1;t>=0;--t){
        if(edge&&j==N)rhs+=edge[t*gridDim.x+blockIdx.x];
        double y=scan(shared,n,j,1,d*rhs,l);
        y=scan(shared,n,j,-1,y,r);
        if(j<n)v[j]=y;
        __syncthreads();
        if(j==1)v[j]-=g.ratio(0)*v[0];
        if(j==N-1)v[j]-=g.ratio(N)*v[N];
        __syncthreads();
        if(j<n){
            out[t*n+j]=v[j];
            if(!isfinite(v[j]))reject(bad);
            rhs=-b0*v[j];
            if(j)rhs-=bm*v[j-1];
            if(j<N)rhs-=bp*v[j+1];
        }
        __syncthreads();
    }
}
}
