#pragma once
#include "surface.cuh"

namespace gd::reduced {
__device__ double unit(Mesh a,int j){
    if(j&&j!=a.K-1)return 1.;
    auto s=a.sides[j!=0];
    return sqrt(1.-s.r/s.d);
}
__global__ void jacobi(Mesh a,double *V,int *bad){
    int i=int(idx());if(i>=a.K)return;
    auto s=a.sides[i!=0];
    if(!i||i==a.K-1)V[i*(a.K+1)]=-s.l/s.d;
    double d=unit(a,i);
    if(!(d>0&&isfinite(d)))reject(bad);
    if(i+1<a.K)V[i*(a.K+1)+1]=d*unit(a,i+1);
}
__global__ void basis(Mesh a,const double *V,double *W,double *J){
    int k=int(idx()),i=k%a.K,j=k/a.K;if(j>=a.K)return;
    double d=unit(a,i);
    J[j+a.K*i]=V[k]/d;
    W[j*a.R+i+1]=V[k]*d;
    if(i==0||i==a.K-1){
        auto s=a.sides[i!=0];
        W[j*a.R+(i?a.R-1:0)]=-(s.l*d*V[k]+s.r*V[i?k-1:k+1])/s.d;
    }
}
__global__ void shift(Mesh a,Line l,const double *e){
    int k=int(idx()),i=k%l.S,j=k/l.S;if(j>=a.K)return;
    Pair p=a.rows[i];
    p.a.d+=a.cross[i].x*e[j];p.b.d+=a.cross[i].y*e[j];l.rows[k]=p;
}
__global__ void response(Mesh a,const double *v,double *H){
    int k=int(idx()),i=k/a.P,j=k%a.K,t=(k%a.P)/a.K,S=a.g.S,T=a.g.T;
    if(i>=S+T)return;
    auto z=v+j*S*T;
    H[k]=i<S?z[t*S+i]:t>i-S?0.:z[(T-(i-S)+t)*S-1];
}
__global__ void instant(Mesh a,const double *H,const double *W,const double *J,double *scale){
    int i=int(idx());if(i>=a.K)return;
    double sum=0.;
    for(int j=0;j<a.K;++j)sum+=W[j*a.R+i+1]*H[a.g.S*a.P+j]*J[i*a.K+j];
    scale[i]=sum*sum;
}
__global__ void terminal(Model p,Mesh a,double *root,double *linear){
    int i=int(idx());if(i>=a.F)return;
    int j=a.g.x[a.g.m-a.F+i];root[i]=j<0?0.:sqrt(diag(p,j));linear[i]=j<0?0.:p.c[j];
}
__global__ void product(int n,const double *u,const double *v,double *z){
    int i=int(idx());if(i<n)z[i]=u[i]*v[i];
}
template<bool adj> __global__ void multiply(Mesh a,const double *H,const double *u,double *z){
    int i=int(idx()),k=i%a.K,m=a.g.S+a.g.T;
    if(i/a.K>=(adj?a.g.T:m))return;
    double s=0.;
    for(int t=0;t<(adj?m:a.g.T);++t)
        s=fma(H[adj?t*a.P+i:(i/a.K)*a.P+t*a.K+k],u[t*a.K+k],s);
    z[i]=s;
}
struct Response {
    Work &w;
    Mesh a;
    int K,P,F,R,S,T,L;
    Line line;
    double *W,*J,*H,*U,*V,*buf,*tmp,*root,*scale,*lin;
    Response(Work& work,Mesh mesh,Model p):w(work),a(mesh),K(a.K),P(a.P),F(a.F),
        R(a.R),S(a.g.S),T(a.g.T),L(S+T),
        line{S,T,w.mem.alloc<Pair>(K*S),w.vec(K*S),w.vec(K*S),w.vec(K*S)},
        W(w.vec(K*R)),J(w.vec(K*K)),H(w.vec(P*L)),U(w.vec(P)),V(w.vec(K*L)),buf(w.vec(P*S)),
        tmp(w.vec(std::max(P,F))),root(w.vec(F)),scale(w.vec(K)),lin(w.vec(F+P,true)){
        w.dense();
        auto E=w.vec(K*K,true),values=w.vec(K);
        jacobi<<<1,256>>>(a,E,w.bad);
        w.check();
        int len=0;
        ok(cusolverDnDsyevd_bufferSize(w.dn,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,K,E,K,values,&len));
        ok(cusolverDnDsyevd(w.dn,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,K,E,K,values,w.vec(len),len,w.bad));
        w.check();
        basis<<<blocks(K*K),256>>>(a,E,W,J);
        shift<<<blocks(K*S),256>>>(a,line,values);
        factor<<<K,1>>>(line,w.bad);
        propagate<<<K,blocks(S,32)*32,5*S*sizeof(double)>>>(line,nullptr,nullptr,nullptr,buf,w.bad);
        response<<<blocks(P*L),256>>>(a,buf,H);
        instant<<<1,256>>>(a,H,W,J,scale);
        terminal<<<blocks(F),256>>>(p,a,root,lin);
        w.ops.factors+=K+1;w.ops.solves+=P;w.ops.kernel_launches+=8;w.check();
    }
    void gemm(int m,int n,int k,const double *A,int lda,const double *B,int ldb,double *C,
              bool t=false,bool u=false,double s=1.){
        double zero=0.;
        ok(cublasDgemm(w.h,t?CUBLAS_OP_T:CUBLAS_OP_N,u?CUBLAS_OP_T:CUBLAS_OP_N,
                       m,n,k,&s,A,lda,B,ldb,&zero,C,m));
    }
    void controls(const double *x){
        product<<<blocks(P),256>>>(P,x,a.g.h,tmp);
        gemm(K,T,K,J,K,tmp,K,U);
    }
    void apply(const double *x,double *z){
        controls(x);
        multiply<false><<<blocks(K*L),256>>>(a,H,U,V);
        gemm(R,S,K,W,R,V,K,z);
        gemm(K,T,K,W+1,R,V+K*S,K,z+F);
        product<<<blocks(F),256>>>(F,z,root,z);
        w.ops.a_calls++;w.ops.kernel_launches+=3;
    }
    void adjoint(const double *z,double *x,bool weighted=true){
        const double *y=z;
        if(weighted){
            product<<<blocks(F),256>>>(F,z,root,tmp);y=tmp;w.ops.kernel_launches++;
        }
        gemm(K,S,R,W,R,y,R,V,true);
        gemm(K,T,K,W+1,R,z+F,K,V+K*S,true);
        multiply<true><<<blocks(P),256>>>(a,H,V,U);
        gemm(K,T,K,J,K,U,K,x,true);
        product<<<blocks(P),256>>>(P,x,a.g.h,x);
        w.ops.at_calls++;w.ops.kernel_launches+=2;
    }
};
__global__ void primal(Model p,Mesh a,Box b,Point out,const double *v,double *c,int *bad){
    int i=int(idx());auto g=a.g;
    if(i<a.P)out.x[g.u[i]]=b.x[i];
    if(i<g.n&&g.pos[i]<0&&!g.input(p,i)){
        double d=diag(p,i);
        double x=d>0?-p.c[i]/d:p.c[i]>0?p.l[i]:p.c[i]<0?p.u[i]:0.;
        out.x[i]=project(x,p.l[i],p.u[i]);
    }
    if(i>=g.m)return;
    int j=g.x[i];
    if(j>=0){
        double x=v[i];
        if((i%a.F)/a.R==g.S-1)x=b.x[a.P+(i/a.F)*a.K+i%a.R-1];
        if(!isfinite(x))reject(bad);
        out.x[j]=x;
    }
    if(i>=g.m-a.F)c[i%a.F]=j<0?0.:fma(diag(p,j),out.x[j],p.c[j]);
}
__global__ void duals(Mesh a,Point out,const double *v,const double *c){
    int k=int(idx());auto g=a.g;
    if(k>=g.m||g.row[k]<0)return;
    int t=k/a.F,i=(k%a.F)/a.R,j=k%a.R,b=(k/a.R)*a.K;
    double y;
    if(j&&j<=a.K)y=v[b+j-1];
    else{
        int q=b+(j?a.K-1:0);
        auto h=a.cross[i];
        double d=t==g.T-1?c[k%a.F]:0.;
        y=(d-h.x*v[q]-(t+1<g.T?h.y*v[q+a.K*g.S]:0.))/a.sides[j!=0].d;
    }
    out.y[g.row[k]]=y;
}
__global__ void side_normal(Mesh a,Box b,Point out){
    int i=int(idx());if(i<a.P){out.z[a.g.x[a.trace(i)]]=b.z[a.P+i];out.z[a.g.u[i]]=b.z[i];}
}
inline void recover(Response &op,Model p,Box b,Point out,double *v,double *c){
    auto &w=op.w;auto a=op.a;
    int K=a.K,T=a.g.T,S=a.g.S,R=a.R,threads=blocks(S,32)*32;
    op.controls(b.x);
    propagate<<<K,threads,5*S*sizeof(double)>>>(op.line,nullptr,nullptr,op.U,op.buf,w.bad);
    op.gemm(R,S*T,K,op.W,R,op.buf,S*T,v,false,true);
    primal<<<blocks(std::max(a.g.m,a.g.n)),256>>>(p,a,b,out,v,c,w.bad);
    op.gemm(S,K,R,c,R,op.W,R,op.V,true);
    op.gemm(K,T,K,op.W+1,R,b.z+a.P,K,op.U,true,false,-1.);
    transpose<<<K,threads,5*S*sizeof(double)>>>(op.line,op.V,op.buf,w.bad,op.U);
    op.gemm(K,S*T,K,op.J,K,op.buf,S*T,v,true,true);
    duals<<<blocks(a.g.m),256>>>(a,out,v,c);
    normals<<<blocks(a.g.n),256>>>(p,out,w.bad);
    side_normal<<<blocks(a.P),256>>>(a,b,out);
    w.ops.solves+=2*a.P;w.ops.kernel_launches+=7;
    w.check();
}
}
