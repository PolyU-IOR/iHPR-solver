#pragma once
#include "../../hpr/interval_hpr.cuh"

// Monotone elimination of cost-free variables in convex inequalities.
// Each eliminated column owns its unique negative row. All its other
// incidences are nonnegative. Substitution and its adjoint use the same DAG.
namespace gd::reduced::flow {
struct System {
    int m,n,l,k;
    int *owner,*pivot,*role,*end;
    double *inv,*bias,*price;
    __device__ double sign(Model p,int r)const{
        return r>=l?-1.:isfinite(p.AU[r])?1.:-1.;
    }
    __device__ double coef(Model p,int j,int &r)const{
        r=role[p.AT.col_ind[j]];
        return r<0?0.:p.AT.values[j]*sign(p,r);
    }
};
__global__ void rows(Model p,System s,int *bad){
    int i=int(idx());if(i>=s.m)return;
    s.owner[i]=-1;
    if(i<s.l){
        if(isfinite(p.AL[i])==isfinite(p.AU[i]))reject(bad);
        s.role[i]=i;
        s.bias[i]=isfinite(p.AU[i])?-p.AU[i]:p.AL[i];
    }else{
        int q=i-s.l,begin=p.row_cone_offsets[q];
        s.role[begin]=i;
        s.role[begin+1]=-1;
        s.bias[i]=p.qc.offset[q];
        for(size_t j=begin+2;j<p.row_cone_offsets[q+1];++j)s.role[j]=-2-q;
    }
}
__global__ void columns(Model p,System s,int *bad){
    int j=int(idx());if(j>=s.n)return;
    int i=-1;
    s.pivot[j]=-1;
    double d=0.;
    for(size_t t=p.Q.row_ptr[j];t<p.Q.row_ptr[j+1];++t)
        if(p.Q.col_ind[t]!=size_t(j)||p.Q.values[t]<0.)reject(bad);
    if(diag(p,j)>0.)return;
    if(isfinite(p.l[j])||isfinite(p.u[j])||p.c[j]!=0.)return reject(bad);
    for(size_t t=p.AT.row_ptr[j];t<p.AT.row_ptr[j+1];++t){
        int r;double a=s.coef(p,int(t),r);
        if(r<-1)return reject(bad);
        if(a<0.){
            if(i>=0)return reject(bad);
            i=r;d=-a;
        }
    }
    if(i<0||atomicCAS(s.owner+i,-1,j)!=-1)return reject(bad);
    s.pivot[j]=i;s.inv[i]=1./d;
}
__global__ void terminals(System s,int *count){
    int i=int(idx());if(i<s.m)s.end[i]=s.owner[i]<0?atomicAdd(count,1):-1;
}
bool detect(Work& w,Model p,System& s){
    int L=int(p.A.nrow-p.qc.cone_dim),m=L+int(p.qc.count),n=int(p.Q.ncol);
    if(!m||m>1<<22||n>1<<22)return false;
    auto ints=[&](size_t k){return w.mem.alloc<int>(k);};
    s={m,n,L,0,ints(m),ints(n),ints(p.A.nrow),ints(m),w.vec(m),w.vec(m),nullptr};
    auto count=w.mem.alloc<int>(1,true);
    rows<<<blocks(m),256>>>(p,s,w.bad);
    columns<<<blocks(n),256>>>(p,s,w.bad);
    terminals<<<blocks(m),256>>>(s,count);
    w.ops.kernel_launches+=3;
    int k=s.k=read_control(count);
    if(read_control(w.bad)||k<1||k>16||k*std::max(n,m)>1<<24)return false;
    s.price=w.vec(k*m);
    return true;
}

struct Link {
    int *next;
    double *a,*b;
    Link(Work& w,System s):next(w.mem.alloc<int>(s.m)),a(w.vec(s.m)),b(w.vec(s.m*s.k)){}
};
struct Chain {
    Link f,g;
    int *done,*wait;
    double *state;
    Chain(Work& w,System s):f(w,s),g(w,s),done(w.mem.alloc<int>(s.m)),
        wait(w.mem.alloc<int>(1)),state(w.vec(s.m)){}
};
// Join all completed predecessors. Jump over up to one unfinished edge.
// A negative successor is either final (-1) or waiting for a branch (-2).
struct Join {
    int next=-1;
    double a=0.,b=0.;
    __device__ void take(int j,double v,int *done,double *solution){
        if(!v)return;
        if(done[j])b=fma(v,solution[j],b);
        else if(next==-1){next=j;a=v;}
        else next=-2;
    }
};
template<bool adjoint> __global__ void begin(Model p,System s,Chain c,const double *x,double *res){
    int t=int(idx()),i=t%s.m,h=t/s.m;
    if(h>=(adjoint?s.k:1))return;
    Join y;
    double *out=res+h*s.m;
    if(c.done[i])y.b=out[i];
    else if(s.owner[i]<0)y.b=double(h==s.end[i]);
    else if(adjoint){
        int j=s.owner[i];
        for(size_t u=p.AT.row_ptr[j];u<p.AT.row_ptr[j+1];++u){
            int r;double a=s.coef(p,int(u),r);
            if(a>0.)y.take(r,a*s.inv[i],c.done,out);
        }
    }else{
        Mat a=i<s.l?p.A:p.qc.linear;
        int r=i<s.l?i:i-s.l;
        y.b=s.bias[i];
        for(size_t u=a.row_ptr[r];u<a.row_ptr[r+1];++u){
            int j=int(a.col_ind[u]);
            double v=a.values[u]*(i<s.l?s.sign(p,i):1.);
            if(s.pivot[j]<0)y.b=fma(v,x[j],y.b);
            else if(v>0.)y.take(s.pivot[j],v,c.done,out);
        }
        if(i>=s.l){
            Mat d=p.qc.diagonal;
            for(size_t u=d.row_ptr[r];u<d.row_ptr[r+1];++u){
                double v=x[d.col_ind[u]];
                y.b=fma(.5*d.values[u]*v,v,y.b);
            }
        }
        y.a*=s.inv[i];y.b*=s.inv[i];
    }
    c.f.b[t]=y.b;
    if(!h){c.f.a[i]=y.a;c.f.next[i]=y.next;}
}
__global__ void jump(int m,int n,Link f,Link g){
    int t=int(idx());if(t>=n)return;
    int i=t%m,j=f.next[i];
    g.b[t]=j<0?f.b[t]:fma(f.a[i],f.b[t-i+j],f.b[t]);
    if(t==i){
        g.a[i]=j<0?0.:f.a[i]*f.a[j];
        g.next[i]=j<0?j:f.next[j];
    }
}
__global__ void finish(int m,int n,Link f,double *out,int *done,int *wait,int *bad){
    int t=int(idx());if(t>=n)return;
    int i=t%m;
    if(f.next[i]==-1){
        if(!isfinite(f.b[t]))reject(bad);
        out[t]=f.b[t];
        if(i==t)done[i]=1;
    }else if(i==t)atomicAdd(wait,1);
}
template<bool transpose> bool substitute(Work &w,Model p,System s,Chain &c,const double *x=nullptr){
    int m=s.m,n=m*(transpose?s.k:1),g=blocks(n),left=m;
    auto out=transpose?s.price:c.state;
    cuda_ok(cudaMemsetAsync(c.done,0,m*sizeof(int)));
    for(int stage=0;stage<8&&w.live();++stage){
        cuda_ok(cudaMemsetAsync(c.wait,0,sizeof(int)));
        begin<transpose><<<g,256>>>(p,s,c,x,out);
        for(int r=1;r<m;r*=2){
            jump<<<g,256>>>(m,n,c.f,c.g);
            std::swap(c.f,c.g);++w.ops.kernel_launches;
        }
        finish<<<g,256>>>(m,n,c.f,out,c.done,c.wait,w.bad);
        w.ops.kernel_launches+=2;
        int remain=read_control(c.wait);
        if(!remain){++w.ops.solves;return !read_control(w.bad);}
        if(remain>=left)return false;
        left=remain;
    }
    return false;
}
}
