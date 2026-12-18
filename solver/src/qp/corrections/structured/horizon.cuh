#pragma once
#include "line.cuh"

namespace gd::reduced {
__device__ int degree(Mat a,int i){return int(a.row_ptr[i+1]-a.row_ptr[i]);}
__device__ double diag(Model p,int i){return degree(p.Q,i)?p.Q.values[p.Q.row_ptr[i]]:0.;}
__device__ double entry(Mat a,int i,int j){
    size_t k=position(a,i,j);
    return k==SIZE_MAX?0.:a.values[k];
}
struct Grid {
    int S,T,n,m;
    int *own,*prev,*next,*time,*pos,*x,*row,*u,*used;
    double *h,*f;
    __device__ bool input(Model p,int i)const{return p.l[i]!=p.u[i]&&degree(p.AT,i)==1;}
    __device__ void assign(int k,int col,int r,int *bad){
        if(col<0||r<0||k<0||k>=m||atomicCAS(pos+col,-1,k)!=-1||
           atomicCAS(x+k,-1,col)!=-1||atomicCAS(used+r,-1,k)!=-1){reject(bad);return;}
        row[k]=r;
    }
};
__global__ void count_inputs(Model p,int *count,int *bad){
    int i=int(idx());if(i>=int(p.Q.ncol))return;
    if(degree(p.Q,i)>0&&(degree(p.Q,i)!=1||p.Q.col_ind[p.Q.row_ptr[i]]!=size_t(i)))reject(bad);
    if(p.l[i]!=p.u[i]&&degree(p.AT,i)==1)atomicAdd(count,1);
    if(i<int(p.A.nrow)){
        int d=degree(p.A,i);
        if(p.AL[i]!=p.AU[i]||!isfinite(p.AL[i])||(d!=2&&d!=3&&d!=4&&d!=6))reject(bad);
    }
}
// The two positive centers of a two-layer row order consecutive layers.
// Arbitrary column permutations preserve the two coefficient roles.
__global__ void predecessor(Model p,Grid g,int *bad,int width){
    int r=int(idx());if(r>=int(p.A.nrow)||degree(p.A,r)!=width)return;
    int i=-1,j=-1;
    double a=0,b=0;
    for(size_t k=p.A.row_ptr[r];k<p.A.row_ptr[r+1];++k)if(p.A.values[k]>0){
        if(j>=0){reject(bad);return;}
        if(p.A.values[k]>a){b=a;j=i;a=p.A.values[k];i=int(p.A.col_ind[k]);}
        else {b=p.A.values[k];j=int(p.A.col_ind[k]);}
    }
    if(i<0||j<0||b>=a||atomicCAS(g.own+i,-1,r)!=-1||atomicCAS(g.next+j,-1,i)!=-1){
        reject(bad);return;
    }
    g.prev[i]=j;
}
__global__ void layers(Model p,Grid g,int *bad){
    int i=int(idx());
    if(i>=g.n||g.own[i]<0||g.next[i]>=0)return;
    for(int t=g.T-1;t>=0;--t){
        if(i<0||p.l[i]==p.u[i]||atomicCAS(g.time+i,-1,t)!=-1){reject(bad);return;}
        i=g.prev[i];
    }
    if(i>=0&&p.l[i]!=p.u[i])reject(bad);
}
__global__ void initial(Model p,Grid g,int *bad,int width){
    int i=int(idx());if(i>=g.n||g.time[i]!=0||g.own[i]>=0)return;
    for(size_t k=p.AT.row_ptr[i];k<p.AT.row_ptr[i+1];++k){
        int r=int(p.AT.col_ind[k]);
        if(degree(p.A,r)!=width||p.AT.values[k]<=0)continue;
        int pos=0;
        for(size_t j=p.A.row_ptr[r];j<p.A.row_ptr[r+1];++j)pos+=p.A.values[j]>0;
        if(pos==1){
            if(g.own[i]>=0)reject(bad);
            g.own[i]=r;
        }
    }
    if(g.own[i]<0)reject(bad);
}
__global__ void controlled(Model p,Grid g,int *bad){
    int i=int(idx());if(i>=g.n||!g.input(p,i))return;
    int r=int(p.AT.col_ind[p.AT.row_ptr[i]]),j=-1,t=-1;
    for(size_t k=p.A.row_ptr[r];k<p.A.row_ptr[r+1];++k){
        int c=int(p.A.col_ind[k]);if(c==i)continue;
        if(g.time[c]<0){if(j>=0)reject(bad);j=c;}
        else{if(t>=0&&t!=g.time[c])reject(bad);t=g.time[c];}
    }
    if(j<0||t<0||atomicCAS(g.u+t,-1,i)!=-1){reject(bad);return;}
    g.h[t]=-p.AT.values[p.AT.row_ptr[i]];
    g.assign((t+1)*g.S-1,j,r,bad);
}
__global__ void backbone(Model p,Grid g,int *bad){
    int head=g.x[g.m-1],r=g.row[g.m-1];
    if(head<0||r<0){reject(bad);return;}
    int i=-1;
    for(size_t k=p.A.row_ptr[r];k<p.A.row_ptr[r+1];++k){
        int j=int(p.A.col_ind[k]);
        if(g.time[j]==g.T-1&&g.own[j]>=0&&entry(p.A,g.own[j],head)!=0)i=j;
    }
    for(int a=g.S-2;a>=1;--a){
        if(i<0||g.own[i]<0){reject(bad);return;}
        int next=-1,row=g.own[i];
        g.assign(g.m-g.S+a,i,row,bad);
        for(size_t k=p.A.row_ptr[row];k<p.A.row_ptr[row+1];++k){
            int c=int(p.A.col_ind[k]);
            if(c!=head&&c!=i&&g.time[c]==g.T-1){
                if(next>=0)reject(bad);
                next=c;
            }
        }
        head=i;i=next;
    }
    if(i>=0)reject(bad);
}
__global__ void paths(Grid g,int *bad){
    int j=int(idx())+1;if(j>=g.S-1)return;
    int i=g.x[g.m-g.S+j];
    for(int t=g.T-2;t>=0;--t){
        if(i<0||(i=g.prev[i])<0||g.time[i]!=t){reject(bad);return;}
        g.assign(t*g.S+j,i,g.own[i],bad);
    }
}
__global__ void opposite(Model p,Grid g,int *bad){
    int r=int(idx());if(r>=g.m||g.used[r]>=0)return;
    int d=degree(p.A,r);
    if(d!=2&&d!=3){reject(bad);return;}
    int i=-1,t=-1;
    for(size_t k=p.A.row_ptr[r];k<p.A.row_ptr[r+1];++k){
        int c=int(p.A.col_ind[k]);
        if(g.time[c]<0){if(i>=0)reject(bad);i=c;}
        else if(g.pos[c]%g.S==1)t=g.time[c];
    }
    if(i<0||t<0){reject(bad);return;}
    g.assign(t*g.S,i,r,bad);
}
__global__ void stencils(Model p,Grid g,Line line,int *bad){
    int j=int(idx());if(j>=g.S)return;
    int k=g.m-g.S+j,r=g.row[k],N=g.S-1;
    if(r<0){reject(bad);return;}
    auto v=[&](int i){return entry(p.A,r,g.x[i]);};
    Pair a{};
    a.a={v(!j?k+2:k-1),v(k),v(j==N?k-2:k+1)};
    if(j&&j<N){
        k-=g.S;
        a.b={v(k-1),v(k),v(k+1)};
        if(!(a.a.d>a.b.d&&a.b.d>0&&a.a.l<0&&a.a.r<0&&a.b.l<0&&a.b.r<0))reject(bad);
    }
    line.rows[j]=a;
}
__global__ void check_map(Model p,Grid g,int *bad){
    int i=int(idx());if(i>=g.n)return;
    if(i<g.m&&(g.row[i]<0||g.x[i]<0||g.used[i]<0))reject(bad);
    if(i<g.T&&g.u[i]<0)reject(bad);
    if(g.pos[i]<0&&!g.input(p,i)&&p.l[i]!=p.u[i])reject(bad);
    if(g.pos[i]>=0&&(p.l[i]==p.u[i]||g.input(p,i)||
            (g.pos[i]<g.m-g.S&&(diag(p,i)!=0.||p.c[i]!=0.))))reject(bad);
}
// Check all original coefficients. Anything not in the dynamics must be
// fixed, with its exact contribution carried into the forcing.
__global__ void check_rows(Model p,Grid g,Line line,int *bad){
    int k=int(idx());if(k>=g.m)return;
    int j=k%g.S,t=k/g.S,r=g.row[k],N=g.S-1;
    auto q=line.rows[j];
    double f=p.AL[r];
    int found=0;
    for(size_t w=p.A.row_ptr[r];w<p.A.row_ptr[r+1];++w){
        int c=int(p.A.col_ind[w]),l=g.pos[c];
        if(p.l[c]==p.u[c]){f=fma(-p.A.values[w],p.l[c],f);continue;}
        double v=0.;
        if(c==g.u[t]&&j==N)v=-g.h[t];
        if(l>=0){
            if(l==k)v=q.a.d;
            else if(l==(!j?k+2:k-1))v=q.a.l;
            else if(l==(j==N?k-2:k+1))v=q.a.r;
            else if(l==k-g.S-1)v=q.b.l;
            else if(l==k-g.S)v=q.b.d;
            else if(l==k-g.S+1)v=q.b.r;
        }
        if(v!=p.A.values[w])reject(bad);
        ++found;
    }
    int want=(q.a.l!=0)+(q.a.d!=0)+(q.a.r!=0)+(j==N)+3*int(t>0&&j&&j<N);
    if(found!=want||!isfinite(f)||!q.a.d)reject(bad);
    g.f[k]=f;
}

inline bool extract(Work &w,Model p,Grid& g,Line& line){
    int n=int(p.Q.ncol),m=int(p.A.nrow);
    auto count=w.mem.alloc<int>(1,true);
    count_inputs<<<blocks(n),256>>>(p,count,w.bad);w.ops.kernel_launches++;
    if(read_control(w.bad))return false;
    int T=read_control(count);
    if(T<2||T>4096||m%T||m/T<5||m/T>1024||n<m+T)return false;
    int S=m/T;
    auto slot=[&](int size){
        auto v=w.mem.alloc<int>(size);
        cuda_ok(cudaMemsetAsync(v,-1,size*sizeof(int)));return v;
    };
    g={S,T,n,m,slot(n),slot(n),slot(n),slot(n),slot(n),slot(m),slot(m),slot(T),slot(m),w.vec(T),w.vec(m)};
    line={S,T,w.mem.alloc<Pair>(S),w.vec(S),w.vec(S),w.vec(S)};
    predecessor<<<blocks(m),256>>>(p,g,w.bad,6);
    layers<<<blocks(n),256>>>(p,g,w.bad);
    initial<<<blocks(n),256>>>(p,g,w.bad,3);
    controlled<<<blocks(n),256>>>(p,g,w.bad);
    w.ops.kernel_launches+=4;
    if(read_control(w.bad))return false;
    backbone<<<1,1>>>(p,g,w.bad);
    paths<<<blocks(S),256>>>(g,w.bad);
    opposite<<<blocks(m),256>>>(p,g,w.bad);
    check_map<<<blocks(n),256>>>(p,g,w.bad);
    w.ops.kernel_launches+=4;
    if(read_control(w.bad))return false;
    stencils<<<blocks(S),256>>>(p,g,line,w.bad);
    check_rows<<<blocks(m),256>>>(p,g,line,w.bad);
    w.ops.kernel_launches+=2;
    return !read_control(w.bad);
}
}
