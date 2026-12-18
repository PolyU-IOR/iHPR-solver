#pragma once
#include "horizon.cuh"

namespace gd::reduced::elliptic {
// The open side fixes the orientation of a rectangular product graph.
// All other boundary variables are affine functions of adjacent vertices.
struct Product {
    int n,m,N,L,J;
    int *own,*pos,*x,*tag,*ctrl,*first,*pivot;
    int2 *bound;
    double *diag0,*rhs,*q,*c,*lo,*hi,*h,*vertical,*along,*off,*peak;
    __device__ int id(int k)const{return own[x[k]];}
};
__global__ void centers(Model p,Product a,int *bad){
    int i=int(idx());if(i>=a.n)return;
    if(degree(p.Q,i)&&(degree(p.Q,i)!=1||p.Q.col_ind[p.Q.row_ptr[i]]!=size_t(i)))reject(bad);
    if(i>=a.m)return;
    if(p.AL[i]!=p.AU[i]||!isfinite(p.AL[i])||(degree(p.A,i)!=2&&degree(p.A,i)!=5))reject(bad);
    if(degree(p.A,i)!=5)return;
    int col=-1;
    for(size_t t=p.A.row_ptr[i];t<p.A.row_ptr[i+1];++t)if(p.A.values[t]>0){
        if(col>=0)reject(bad);
        col=int(p.A.col_ind[t]);
    }
    if(col<0||atomicCAS(a.own+col,-1,i)!=-1)reject(bad);
}
__global__ void exposure(Model p,Product a,int *bad){
    int c=int(idx());if(c>=a.n||a.own[c]<0)return;
    int r=a.own[c];
    for(size_t i=p.A.row_ptr[r];i<p.A.row_ptr[r+1];++i){
        int j=int(p.A.col_ind[i]);
        if(a.own[j]<0&&degree(p.AT,j)==1&&atomicCAS(a.tag+c,-1,j)!=-1)reject(bad);
    }
}
__global__ void origin(Model p,Product a,int *bad){
    int c=int(idx());if(c>=a.n||a.tag[c]<0)return;
    int r=a.own[c],count=0;
    for(size_t i=p.A.row_ptr[r];i<p.A.row_ptr[r+1];++i){
        int j=int(p.A.col_ind[i]);count+=c!=j&&a.tag[j]>=0;
    }
    if(count==1)atomicMin(a.first,c);else if(count!=2)reject(bad);
}
__global__ void order(Model p,Product a,int *bad){
    int i=*a.first,prev=-1;
    for(int k=0;k<a.N;++k){
        if(i<0||i>=a.n||a.own[i]<0||a.tag[i]<0||a.pos[i]>=0){reject(bad);return;}
        int next=-1,r=a.own[i],s=a.J-a.N+k;
        a.x[s]=i;a.pos[i]=s;a.ctrl[k]=a.tag[i];
        for(size_t w=p.A.row_ptr[r];w<p.A.row_ptr[r+1];++w){
            int c=int(p.A.col_ind[w]);
            if(c!=i&&c!=prev&&a.tag[c]>=0)next=c;
        }
        prev=i;i=next;
    }
    if(i>=0)reject(bad);
}
// Before labeling a layer, each cell on the preceding layer has exactly
// one unlabelled interior neighbor. Synchronize before publishing labels.
__global__ void layer(Model p,Product a,int *bad){
    for(int j=a.L-2;j>=0;--j){
        for(int i=threadIdx.x;i<a.N;i+=blockDim.x){
            int k=j*a.N+i,c=a.x[k+a.N],next=-1;
            if(c>=0){
                int r=a.own[c];
                for(size_t w=p.A.row_ptr[r];w<p.A.row_ptr[r+1];++w){
                    int q=int(p.A.col_ind[w]);
                    if(a.own[q]>=0&&a.pos[q]<0){
                        if(next>=0)reject(bad);
                        next=q;
                    }
                }
            }
            a.x[k]=next;
        }
        __syncthreads();
        for(int i=threadIdx.x;i<a.N;i+=blockDim.x){
            int k=j*a.N+i,c=a.x[k];
            if(c<0||atomicCAS(a.pos+c,-1,k)!=-1)reject(bad);
        }
        __syncthreads();
    }
}
struct Side {int row;double r,s,d;};
__device__ Side side(Model p,int row,int x,int ghost){
    int r=int(p.AT.row_ptr[ghost]);
    int q=int(p.AT.col_ind[r])==row?r+1:r;
    int i=int(p.AT.col_ind[q]);
    double d=p.AT.values[q];
    return {i,-entry(p.A,i,x)/d,p.AL[i]/d,d};
}
__global__ void reduce(Model p,Product a,int *bad){
    int k=int(idx());if(k>=a.J)return;
    int i=k%a.N,j=k/a.N,x=a.x[k],row=a.own[x];
    int2 selected={x,x};
    double l=p.l[x],u=p.u[x],q=diag(p,x),c=p.c[x],d=0.,b=p.AL[row];
    int seen=0;
    for(size_t w=p.A.row_ptr[row];w<p.A.row_ptr[row+1];++w){
        int y=int(p.A.col_ind[w]),v=a.pos[y];double g=p.A.values[w];
        if(y==x){d+=g;continue;}
        if(v>=0){
            if(i&&v==k-1)seen|=1;
            else if(i+1<a.N&&v==k+1)seen|=2;
            else if(v==k-a.N)seen|=4;
            else if(v==k+a.N)seen|=8;
            else reject(bad);
        }else if(j==a.L-1&&y==a.ctrl[i])a.h[i]=-g;
        else{
            if(a.own[y]>=0||degree(p.AT,y)!=2){reject(bad);return;}
            auto e=side(p,row,x,y);
            if(degree(p.A,e.row)!=2||!e.r||!isfinite(e.r)||!isfinite(e.s)){reject(bad);return;}
            double left=((e.r>0?p.l[y]:p.u[y])-e.s)/e.r;
            double right=((e.r>0?p.u[y]:p.l[y])-e.s)/e.r;
            if(left>l){l=left;selected.x=y;}
            if(right<u){u=right;selected.y=y;}
            double qg=diag(p,y);
            c+=e.r*fma(qg,e.s,p.c[y]);q+=e.r*e.r*qg;
            d=fma(g,e.r,d);b=fma(-g,e.s,b);
        }
    }
    if(seen!=((i>0)+2*(i+1<a.N)+4*(j>0)+8*(j+1<a.L))||
       !(l<=u&&isfinite(q)&&isfinite(c)&&isfinite(d)&&isfinite(b)))reject(bad);
    a.lo[k]=l;a.hi[k]=u;a.bound[k]=selected;
    a.q[k]=q;a.c[k]=c;a.diag0[k]=d;a.rhs[k]=b;
    merit::maximum(a.peak,q);
}
__global__ void axes(Model p,Product a){
    int j=int(idx());
    if(j<a.N){
        a.vertical[j*(a.N+1)]=a.diag0[j]-.5*a.diag0[0];
        if(j+1<a.N)a.vertical[j*(a.N+1)+1]=entry(p.A,a.id(j),a.x[j+1]);
    }
    if(j<a.L){
        int k=j*a.N;
        a.along[j]=a.diag0[k]-.5*a.diag0[0];
        if(j+1<a.L)a.off[j]=entry(p.A,a.id(k),a.x[k+a.N]);
    }
    if(j<a.J&&a.q[j]==*a.peak)atomicMin(a.pivot,j);
}
__device__ double row_weight(Product a,int i){
    return *a.peak>0?a.q[(*a.pivot/a.N)*a.N+i]/ *a.peak:0.;
}
__device__ double column_weight(Product a,int j){return a.q[j*a.N+*a.pivot%a.N];}
__global__ void validate(Model p,Product a,int *bad){
    int k=int(idx());if(k>=a.J)return;
    int i=k%a.N,j=k/a.N,row=a.id(k);
    double d=a.vertical[i*(a.N+1)]+a.along[j];
    if(fabs(d-a.diag0[k])>16*0x1p-52*fabs(a.diag0[k])||
       fabs(row_weight(a,i)*column_weight(a,j)-a.q[k])>16*0x1p-52*a.q[k])reject(bad);
    if(i&&entry(p.A,row,a.x[k-1])!=a.vertical[(i-1)*(a.N+1)+1])reject(bad);
    if(i+1<a.N&&entry(p.A,row,a.x[k+1])!=a.vertical[i*(a.N+1)+1])reject(bad);
    if(j&&entry(p.A,row,a.x[k-a.N])!=a.off[j-1])reject(bad);
    if(j+1<a.L&&entry(p.A,row,a.x[k+a.N])!=a.off[j])reject(bad);
}
inline bool extract(Work &w,Model p,Product &a){
    int n=int(p.Q.ncol),m=int(p.A.nrow),N=n-m;
    if(N<3||N>4096||m<=N||(m-N)%(N+2))return false;
    int L=(m-N)/(N+2),J=N*L;
    if(L<3||L>8192||p.A.nnz!=size_t(5*J+2*(m-J)))return false;
    auto slot=[&](int size,int b=-1){
        auto v=w.mem.alloc<int>(size);
        cuda_ok(cudaMemsetAsync(v,b,size*sizeof(int)));return v;
    };
    a={n,m,N,L,J,slot(n),slot(n),slot(J),slot(n),slot(N),slot(1,0x7f),slot(1,0x7f),
       w.mem.alloc<int2>(J),w.vec(J),w.vec(J),w.vec(J),w.vec(J),w.vec(J),w.vec(J),
       w.vec(N),w.vec(N*N,true),w.vec(L),w.vec(L),w.vec(1,true)};
    centers<<<blocks(n),256>>>(p,a,w.bad);
    exposure<<<blocks(n),256>>>(p,a,w.bad);
    origin<<<blocks(n),256>>>(p,a,w.bad);
    order<<<1,1>>>(p,a,w.bad);
    layer<<<1,512>>>(p,a,w.bad);
    w.ops.kernel_launches+=5;
    if(read_control(w.bad))return false;
    reduce<<<blocks(J),256>>>(p,a,w.bad);w.ops.kernel_launches++;
    if(read_control(w.bad))return false;
    axes<<<blocks(J),256>>>(p,a);
    validate<<<blocks(J),256>>>(p,a,w.bad);w.ops.kernel_launches+=2;
    return !read_control(w.bad);
}
}
