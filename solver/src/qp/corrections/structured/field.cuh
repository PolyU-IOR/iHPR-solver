#pragma once
#include "product_grid.cuh"

namespace gd::reduced::elliptic {
struct Fields {
    Product a;
    double *H,*piv,*W,*U,*field,*v,*z,*coeff;
    int *cuts,*active;
    explicit Fields(Work &w,Product g,int maxcuts):a(g),H(w.vec(a.J)),piv(w.vec(a.J)),
        W(w.vec(std::max(a.J,4*a.N))),U(w.vec(a.J)),field(w.vec(a.J)),v(w.vec(a.N)),z(w.vec(a.N)),
        coeff(w.vec(a.N*maxcuts)),cuts(w.mem.alloc<int>(maxcuts)),active(w.mem.alloc<int>(a.J,true)){}
};
__global__ void factor(Fields f,const double *lambda,int *bad){
    auto a=f.a;
    int k=int(idx());if(k>=a.N)return;
    double d=0.;
    for(int j=0;j<a.L;++j){
        double q=a.along[j]+lambda[k];
        double b=j?a.off[j-1]:0.;
        d=1./fma(-b,b*d,q);
        if(!isfinite(d)||fabs(q*d)>1e13)reject(bad);
        f.piv[k+j*a.N]=d;
    }
    for(int j=a.L-1;j>=0;--j){
        int i=k+j*a.N;
        f.H[i]=f.piv[i]*(j+1==a.L?1.:-a.off[j]*f.H[i+a.N]);
    }
}
__global__ void tridiagonal(Fields f){
    auto a=f.a;
    int k=int(idx());if(k>=a.N)return;
    for(int j=1;j<a.L;++j){
        int i=k+j*a.N;
        f.W[i]=fma(-a.off[j-1]*f.piv[i-a.N],f.W[i-a.N],f.W[i]);
    }
    for(int j=a.L-1;j>=0;--j){
        int i=k+j*a.N;
        f.W[i]=f.piv[i]*(f.W[i]-(j+1==a.L?0.:a.off[j]*f.W[i+a.N]));
    }
}
__global__ void weights(Fields f,double *U){
    auto a=f.a;
    int i=int(idx());
    if(i<a.N*a.N)U[i]=a.vertical[i]*row_weight(a,i%a.N);
    if(i<a.J)f.W[i]=f.H[i]*column_weight(a,i/a.N);
}
__global__ void mode_rhs(Fields f){
    auto a=f.a;
    int k=int(idx());if(k>=a.N)return;
    double v=0.;
    for(int j=k;j<a.J;j+=a.N)v=fma(f.H[j],f.W[j],v);
    f.v[k]=v;
}
__global__ void linear(Fields f){
    int i=int(idx());auto a=f.a;
    if(i<a.J)f.U[i]=fma(a.q[i],a.rhs[i],a.c[i]);
}
__global__ void gram(Fields f,double *left,const double *right,double *U){
    int i=int(idx());auto a=f.a;
    if(i<a.N*a.N){
        left[i]*=right[i];
        U[i]=a.vertical[i]*a.h[i%a.N];
    }
}
__global__ void setup(Model p,Fields f,Box b,Iter d){
    auto a=f.a;
    int i=int(idx());if(i>=a.N)return;
    int j=a.ctrl[i];
    b.lo[i]=p.l[j];b.hi[i]=p.u[j];b.x[i]=project(0.,b.lo[i],b.hi[i]);
    b.g[i]=fma(a.h[i],f.z[i],p.c[j]);
    double r=b.K[(a.N+1)*i]+=diag(p,j);
    d.base[i]=r>0?r:fmax(1.,fabs(b.g[i]));
}
__global__ void force(Fields f,Box b){
    int i=int(idx());if(i<f.a.N)f.v[i]=b.x[i]*f.a.h[i];
}
__global__ void synthesis(Fields f){
    int i=int(idx());if(i<f.a.J)f.W[i]=f.H[i]*f.z[i%f.a.N];
}
__global__ void deviation(Fields f,Box b,double *worst,int *bad){
    auto a=f.a;int i=int(idx());if(i>=a.J)return;
    double v=f.field[i]+=a.rhs[i];
    if(!isfinite(v)){reject(bad);return;}
    int k=f.active[i];
    if(k){
        f.U[i]=fma(a.q[i],v,a.c[i])-b.z[a.N+k-1];
    }else{
        f.U[i]=fma(a.q[i],v,a.c[i]);
        int side=v>a.hi[i];
        double t=side?v-a.hi[i]:a.lo[i]-v;
        if(t>0)atomicMax(reinterpret_cast<unsigned long long*>(worst+side),__double_as_longlong(t));
    }
}
__global__ void choose(Fields f,const double *worst,int *picks,double tol){
    auto a=f.a;int i=int(idx());if(i>=a.J||f.active[i])return;
    double v=f.field[i];int side=v>a.hi[i];
    double t=side?v-a.hi[i]:a.lo[i]-v;
    if(t>tol*(1+fabs(v))&&t>=worst[side]*(1.-1e-8)){
        atomicMin(picks+2*side,i);
        atomicMin(picks+2*side+1,a.J-1-i);
    }
}
__global__ void selections(Fields f,int *picks,int start,int cap){
    int count=0;
    for(int i=0;i<4&&count+start<cap;++i)if(picks[i]<f.a.J){
        int k=i%2?f.a.J-1-picks[i]:picks[i];
        if(!count||f.cuts[start+count-1]!=k)f.cuts[start+count++]=k;
    }
    picks[4]=count;
}
__global__ void rows(Fields f,Box b,int start,int count,double *G){
    auto a=f.a;int k=int(idx());if(k>=a.N*count)return;
    int l=k/a.N,i=k%a.N,j=f.cuts[start+l];
    G[k]=a.vertical[(j%a.N)+a.N*i]*f.H[(j/a.N)*a.N+i];
    if(!i){
        int h=a.N+start+l;
        b.lo[h]=a.lo[j]-a.rhs[j];b.hi[h]=a.hi[j]-a.rhs[j];
        b.x[h]=project(f.field[j]-a.rhs[j],b.lo[h],b.hi[h]);
        f.active[j]=start+l+1;
    }
}
__global__ void row_units(Fields f,Iter d,int start,int count){
    int i=int(idx());if(i>=count)return;
    auto a=f.a;
    double s=0.;
    for(int k=0;k<a.N;++k){
        double r=f.coeff[(i+start)*a.N+k]*=a.h[k];
        s=fma(r,r/d.base[k],s);
    }
    d.base[a.N+start+i]=1./fmax(s,1e-16);
}
__global__ void publish(Model p,Fields f,Box b,Point out){
    auto a=f.a;int k=int(idx());if(k>=a.J)return;
    int v=a.x[k],r=a.own[v],j=f.active[k];
    double normal=j?b.z[a.N+j-1]:0.;
    int source=normal>0?a.bound[k].x:a.bound[k].y;
    double x=f.field[k],y=a.diag0[k];
    out.x[v]=x;out.y[r]=y;out.z[v]=source==v?normal:0.;
    if(k>=a.J-a.N){
        int i=k%a.N,c=a.ctrl[i];out.x[c]=b.x[i];out.z[c]=b.z[i];
    }
    for(size_t w=p.A.row_ptr[r];w<p.A.row_ptr[r+1];++w){
        int h=int(p.A.col_ind[w]);
        if(a.own[h]>=0||degree(p.AT,h)!=2)continue;
        auto e=side(p,r,v,h);
        double t=out.x[h]=fma(e.r,x,e.s);
        double z=out.z[h]=source==h?normal/e.r:0.;
        out.y[e.row]=(fma(diag(p,h),t,p.c[h])-z-p.A.values[w]*y)/e.d;
    }
}

struct Basis {
    Work &w;
    Fields f;
    Product a;
    int n,L;
    double *worst;
    int *picks;
    Basis(Work &w_,Product data,int cap):w(w_),f(w,data,cap),a(data),n(a.N),L(a.L),
        worst(w.vec(2)),picks(w.mem.alloc<int>(5)){
        w.dense();
        auto values=w.vec(n);
        int size=0;
        ok(cusolverDnDsyevd_bufferSize(w.dn,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,a.vertical,n,values,&size));
        Pool tmp;
        ok(cusolverDnDsyevd(w.dn,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,a.vertical,n,values,
                            tmp.alloc<double>(size),size,w.bad));
        w.check();
        factor<<<blocks(n),256>>>(f,values,w.bad);
        w.ops.factors+=1+n;w.ops.kernel_launches++;w.check();
        system(a.rhs,a.rhs);
    }
    void gemm(int m,int j,int k,const double *x,const double *y,double *z,bool t=false,bool u=false){
        double one=1.,zero=0.;
        ok(cublasDgemm(w.h,t?CUBLAS_OP_T:CUBLAS_OP_N,u?CUBLAS_OP_T:CUBLAS_OP_N,
                       m,j,k,&one,x,t?k:m,y,u?j:k,&zero,z,m));
    }
    void mv(const double *x,double *z,bool t=false){
        double one=1.,zero=0.;
        ok(cublasDgemv(w.h,t?CUBLAS_OP_T:CUBLAS_OP_N,n,n,&one,a.vertical,n,x,1,&zero,z,1));
    }
    void system(const double *x,double *out){
        gemm(n,L,n,a.vertical,x,f.W,true);
        tridiagonal<<<blocks(n),256>>>(f);
        gemm(n,L,n,a.vertical,f.W,out);
        w.ops.solves+=n;w.ops.kernel_launches++;
    }
    void build(Model p,Box b,Iter d){
        Pool tmp;auto U=tmp.alloc<double>(n*n),left=tmp.alloc<double>(n*n),right=tmp.alloc<double>(n*n);
        auto grid=blocks(n*n);
        weights<<<blocks(std::max(a.J,n*n)),256>>>(f,U);
        gemm(n,n,n,a.vertical,U,left,true);
        gemm(n,n,L,f.W,f.H,right,false,true);
        gram<<<grid,256>>>(f,left,right,U);
        gemm(n,n,n,U,left,right);
        gemm(n,n,n,right,U,b.K,false,true);
        linear<<<blocks(a.J),256>>>(f);
        gemm(n,L,n,a.vertical,f.U,f.W,true);
        mode_rhs<<<blocks(n),256>>>(f);
        mv(f.v,f.z);
        setup<<<blocks(n),256>>>(p,f,b,d);
        w.ops.kernel_launches+=5;
        w.ops.device_bytes=std::max(w.ops.device_bytes,w.mem.bytes+tmp.bytes);
    }
    void recover(Model p,Box b,Point out){
        force<<<blocks(n),256>>>(f,b);
        mv(f.v,f.z,true);
        synthesis<<<blocks(a.J),256>>>(f);
        gemm(n,L,n,a.vertical,f.W,f.field);
        cuda_ok(cudaMemsetAsync(worst,0,2*sizeof(double)));
        deviation<<<blocks(a.J),256>>>(f,b,worst,w.bad);
        system(f.U,a.diag0);
        publish<<<blocks(a.J),256>>>(p,f,b,out);
        w.ops.kernel_launches+=4;w.check();
    }
    int add(Box b,Iter d,int start,int cap,double tol){
        cuda_ok(cudaMemsetAsync(picks,0x7f,4*sizeof(int)));
        choose<<<blocks(a.J),256>>>(f,worst,picks,.001*tol);w.ops.kernel_launches++;
        selections<<<1,1>>>(f,picks,start,cap);w.ops.kernel_launches++;
        int count=read_control(picks+4);
        if(!count)return 0;
        rows<<<blocks(count*n),256>>>(f,b,start,count,f.W);
        gemm(n,count,n,a.vertical,f.W,f.coeff+start*n);
        row_units<<<blocks(count),256>>>(f,d,start,count);
        w.ops.kernel_launches+=2;
        return count;
    }
};
}
