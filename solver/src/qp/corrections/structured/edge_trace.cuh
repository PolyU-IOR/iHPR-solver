#pragma once
#include "faces.cuh"
namespace gd::reduced::elliptic {
// The two powers of the grid inverse give all edge responses and the
// interior tracking Hessian. Neither operation stores a volume-by-edge map.
struct Axis {int n;double *basis,*value;};
__global__ void basis(Axis a,const double *c,int j){
    int i=int(idx()),n=a.n;if(i>=n*n)return;
    double t=double(i/n+1)/(n+1);
    a.basis[i]=sqrt(2./(n+1))*sinpi((i%n+1)*t);
    if(!(i%n)){
        double s=sinpi(.5*t);
        a.value[i/n]=.5*c[0]+c[j]*(2.-4.*s*s);
    }
}
__global__ void divide(Axis x,Axis y,double *f){
    int i=int(idx());if(i<x.n*y.n)f[i]/=x.value[i%x.n]+y.value[i/x.n];
}
__global__ void parallel(Axis x,Axis y,int l,int r,int p,double *out){
    int i=blockIdx.x;
    double v=0.;
    for(int j=threadIdx.x;j<y.n;j+=256){
        double h=1./(x.value[i]+y.value[j]);
        v=fma(y.basis[l+j*y.n]*y.basis[r+j*y.n],p==1?h:h*h,v);
    }
    v=flow::sum(v);
    for(int j=threadIdx.x;j<x.n;j+=256)out[j+i*x.n]=v*x.basis[j+i*x.n];
}
__global__ void cross(Axis x,Axis y,int l,int r,int p,double *out){
    int i=int(idx());if(i>=x.n*y.n)return;
    int a=i%x.n,b=i/x.n;
    double h=1./(x.value[a]+y.value[b]);
    out[i]=x.basis[r+a*x.n]*y.basis[l+b*y.n]*(p==1?h:h*h);
}
__global__ void gather(Lattice d,const double *T,int p,double *out){
    int k=d.k,id=int(idx());if(id>=k*k)return;
    auto u=d.face[id%k],v=d.face[id/k];
    int i=min(u.slot,v.slot),j=max(u.slot,v.slot);
    double z=T[i+j*k];
    out[id]=p==1?z*u.gain*v.observe:z*d.scale[3]*u.gain*v.gain;
}
__global__ void linear_rhs(Lattice d,double *f){
    int i=int(idx());if(i<d.a.J)f[i]=fma(d.scale[3],d.a.rhs[i],d.a.c[i]);
}
struct Traces {
    Work& w;
    Lattice d;
    Axis x,y;
    double *v,*s;
    Traces(Work& work,Lattice data):w(work),d(data){
        w.dense();
        auto axis=[&](int n,int index){
            Axis a{n,w.vec(n*n),w.vec(n)};
            basis<<<blocks(n*n),256>>>(a,d.scale,index);++w.ops.kernel_launches;
            return a;
        };
        x=axis(d.a.N,1);y=axis(d.a.L,2);
        int n=std::max(x.n,y.n);
        v=w.vec(n*n);s=w.vec(n*n);
    }
    void gemm(int m,int n,int k,const double *a,const double *b,double *c,int ld=0){
        double one=1.,zero=0.;
        ok(cublasDgemm(w.h,CUBLAS_OP_N,CUBLAS_OP_N,m,n,k,&one,a,m,b,k,&zero,c,ld?ld:m));
    }
    void inverse(double *f){
        // Orthonormal sine bases are symmetric.
        gemm(x.n,y.n,x.n,x.basis,f,s);
        gemm(x.n,y.n,y.n,s,y.basis,v);
        divide<<<blocks(d.a.J),256>>>(x,y,v);
        gemm(x.n,y.n,x.n,x.basis,v,s);
        gemm(x.n,y.n,y.n,s,y.basis,f);
        ++w.ops.solves;++w.ops.kernel_launches;
    }
    void build(double *B,double *H){
        Pool tmp;int k=d.k;
        auto map=tmp.alloc<double>(k*k);
        int off[]={0,x.n,2*x.n,2*x.n+y.n};
        for(int p:{1,2}){
            for(int i=0;i<4;++i)for(int j=i;j<4;++j){
                Axis a=i<2?x:y,b=i<2?y:x;
                int l=i%2?b.n-1:0;
                auto dest=map+off[i]+off[j]*k;
                if((i<2)==(j<2)){
                    parallel<<<a.n,256>>>(a,b,l,j%2?b.n-1:0,p,v);
                    gemm(a.n,a.n,a.n,v,a.basis,dest,k);
                }else{
                    cross<<<blocks(a.n*b.n),256>>>(a,b,l,j%2?a.n-1:0,p,v);
                    gemm(a.n,b.n,a.n,a.basis,v,s);
                    gemm(a.n,b.n,b.n,s,b.basis,dest,k);
                }
                ++w.ops.kernel_launches;
            }
            gather<<<blocks(k*k),256>>>(d,map,p,p==1?B:H);++w.ops.kernel_launches;
        }
    }
};
}
