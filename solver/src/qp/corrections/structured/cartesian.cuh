#pragma once
#include <cub/block/block_radix_sort.cuh>
// Quadratic transport on a complete Cartesian product. Recover a tensor
// operator from CSR. No assumption on row or column permutations.
namespace gd::reduced::cart {
struct Pivot {double cross,norm;int edge;};
struct Grid {
    int a,b,m,n,*row,*id,*inv;
    __device__ int at(int i,int j)const{return id[i+j*a];}
    __device__ double q(Mat Q,int i,int j,int k,int l)const{
        return entry(Q,at(i,j),at(k,l));
    }
};
bool topology(Work &w,Model p,Grid &g){
    int n=int(p.Q.ncol),m=int(p.A.nrow);
    auto ptr=flow::host(p.AT.row_ptr,n+1),col=flow::host(p.AT.col_ind,2*n);
    std::vector<int> side(m,0),pos(m),rows,id(n,-1),inverse(n);
    for(int j=0;j<n;++j){
        if(ptr[j+1]-ptr[j]!=2)return false;
        int r=int(col[2*j]),s=int(col[2*j+1]);
        if(r==0||s==0)side[r+s]=1;
    }
    int dim[2]={};
    for(int c=0;c<=1;++c)for(int j=0;j<m;++j)if(side[j]==c){
        pos[j]=dim[c]++;rows.push_back(j);
    }
    int a=dim[0],b=dim[1];
    if(a*b!=n||std::min(a,b)<2||std::max(a,b)>512)return false;
    for(int j=0;j<n;++j){
        int r=int(col[2*j]),s=int(col[2*j+1]);
        if(side[r]==side[s])return false;
        if(side[r])std::swap(r,s);
        int k=pos[r]+a*pos[s];
        if(id[k]>=0)return false;
        id[k]=j;inverse[j]=k;
    }
    g={a,b,m,n,w.mem.upload(rows.data(),m),w.mem.upload(id.data(),n),w.mem.upload(inverse.data(),n)};
    return true;
}
__global__ void incidence(Model p,Grid g,int *bad){
    int i=int(idx());if(i>=g.m)return;
    int r=g.row[i];double t=p.A.values[p.A.row_ptr[r]];
    if(!t||!isfinite(p.AL[r])||p.AL[r]!=p.AU[r])return reject(bad);
    for(auto h=p.A.row_ptr[r];h<p.A.row_ptr[r+1];++h)if(p.A.values[h]!=t)return reject(bad);
}
__global__ void pivot(Mat Q,Grid g,Pivot *h,bool locate){
    int r=blockIdx.x,i=g.inv[r];
    double all=0.,cross=0.;
    for(auto k=Q.row_ptr[r]+threadIdx.x;k<Q.row_ptr[r+1];k+=256){
        int j=g.inv[Q.col_ind[k]];double v=fabs(Q.values[k]);
        all=fmax(all,v);
        if(i%g.a==j%g.a||i/g.a==j/g.a)continue;
        cross=fmax(cross,v);
        if(locate&&v==h->cross)atomicMin(&h->edge,int(k));
    }
    if(!locate){
        if(!r&&!threadIdx.x)h->edge=INT_MAX;
        for(int s=16;s;s/=2){
            all=fmax(all,__shfl_down_sync(0xffffffffu,all,s));
            cross=fmax(cross,__shfl_down_sync(0xffffffffu,cross,s));
        }
        if(!(threadIdx.x%32)){merit::maximum(&h->cross,cross);merit::maximum(&h->norm,all);}
    }
}
struct Axis {
    int n;double *U,*S,*P,*u,*v,*rows,*rhs,*peak;
    Axis(Work &w,int d):n(d),U(w.vec(d*d)),S(w.vec(d*d)),P(w.vec(d*d)),u(w.vec(d)),
        v(w.vec(d)),rows(w.vec(d)),rhs(w.vec(d)),peak(w.vec(2,true)){}
};
__global__ void factors(Mat Q,Grid g,Pivot *h,Axis a,bool right){
    int t=int(idx());if(t>=a.n*a.n)return;
    int i=t%a.n,j=t/a.n;
    double d=0.;
    if(h->edge!=INT_MAX){
        int l=0,r=g.n;
        while(r-l>1){int k=(l+r)/2;if(Q.row_ptr[k]<=size_t(h->edge))l=k;else r=k;}
        int f=g.inv[l],s=g.inv[Q.col_ind[h->edge]];
        if(right){
            int x=f%g.a,y=s%g.a;
            d=(g.q(Q,x,i,y,j)-(i==j?g.q(Q,x,0,y,0):0.))/Q.values[h->edge];
        }else{
            int x=f/g.a,y=s/g.a;
            d=g.q(Q,i,x,j,y)-(i==j?g.q(Q,0,x,0,y):0.);
        }
    }
    double v=right?g.q(Q,0,i,0,j)-(i==j?g.q(Q,0,0,0,0):0.):g.q(Q,i,0,j,0);
    a.U[t]=d;a.S[t]=v;
    merit::maximum(a.peak,d);merit::maximum(a.peak+1,v);
}
// At most 512 entries per axis. Reuse P until diagonalization.
// For each row sort the magnitudes of its off-diagonal entries.
__global__ void order(Axis b){
    using Sort=cub::BlockRadixSort<double,256,2>;
    __shared__ typename Sort::TempStorage tmp;
    int j=blockIdx.x;
    double v[2];
    for(int h=0;h<2;++h){
        int y=2*threadIdx.x+h;
        v[h]=y<b.n&&y!=j?fabs(b.U[j+y*b.n]):0.;
    }
    Sort(tmp).SortDescending(v);
    for(int h=0;h<2;++h){
        int y=2*threadIdx.x+h;
        if(y<b.n)b.P[j*b.n+y]=v[h];
    }
}
__device__ double tensor_entry(Axis a,Axis b,int i,int j,int x,int y){
    int u=i+x*a.n,v=j+y*b.n;
    return __fma_rn(a.U[u],b.U[v],j==y?a.S[u]:0.)+(i==x?b.S[v]:0.);
}
// The CSR loader rejects repeated columns. For each row count all predicted
// entries above tol and subtract those present, checking every stored value.
__global__ void verify(Mat Q,Grid g,Pivot *h,Axis a,Axis b,int *bad){
    int r=blockIdx.x,t=g.inv[r],i=t%a.n,j=t/a.n,n=0;
    double tol=1.e-10*h->norm;
    bool mismatch=false;
    if(!isfinite(a.peak[0])||!isfinite(b.peak[0])||
       !isfinite(a.peak[1])||!isfinite(b.peak[1]))return reject(bad);
    for(auto k=Q.row_ptr[r]+threadIdx.x;k<Q.row_ptr[r+1];k+=256){
        int q=g.inv[Q.col_ind[k]];
        double v=tensor_entry(a,b,i,j,q%a.n,q/a.n);
        mismatch|=!(fabs(v-Q.values[k])<=tol);
        n-=fabs(v)>tol;
    }
    if(__syncthreads_or(mismatch)){
        if(!threadIdx.x)reject(bad);
        return;
    }
    for(int x=threadIdx.x;x<a.n;x+=256){
        n+=fabs(tensor_entry(a,b,i,j,x,j))>tol;
        double u=fabs(a.U[i+x*a.n]);
        if(x==i||u*b.P[j*b.n]<=tol)continue;
        // Outside the two axes only U(i,x)*V(j,y) contributes.
        int lo=0,hi=b.n;
        while(lo<hi){
            int k=(lo+hi)/2;
            if(u*b.P[j*b.n+k]>tol)lo=k+1;else hi=k;
        }
        n+=lo;
    }
    for(int y=threadIdx.x;y<b.n;y+=256)if(y!=j)n+=fabs(tensor_entry(a,b,i,j,i,y))>tol;
    if(flow::sum(n)!=0.&&!threadIdx.x)reject(bad);
}
__global__ void mix(Axis a){
    int k=int(idx());if(k>=a.n*a.n)return;
    double d=a.peak[0],v=a.peak[1];
    a.P[k]=(v?a.S[k]/v:0.)+(d?1.4142135623730951*a.U[k]/d:0.);
}
__global__ void extract(Axis a,const double *t,double *d,int h,int *bad){
    int k=int(idx());if(k>=a.n*a.n)return;
    if(k%(a.n+1)==0)d[k/a.n]=t[k];
    else if(!(fabs(t[k])<=1.e-7*a.peak[h]))reject(bad);
}
__global__ void margins(Model p,Grid g,Axis a,int offset){
    int i=int(idx());if(i>=a.n)return;
    double u=0.,v=0.;
    for(int j=0;j<a.n;++j){
        int r=g.row[offset+j];double x=a.P[i*a.n+j];
        u+=x;v=fma(x,p.AL[r]/p.A.values[p.A.row_ptr[r]],v);
    }
    a.rows[i]=u;a.rhs[i]=v;
}
void diagonalize(Work &w,Model p,Grid g,Axis a,int offset){
    auto &m=w.mem;
    int n=a.n,size;
    auto d=w.vec(n),t=w.vec(n*n),q=w.vec(n*n);
    mix<<<blocks(n*n),256>>>(a);
    ok(cusolverDnDsyevd_bufferSize(w.dn,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,a.P,n,d,&size));
    ok(cusolverDnDsyevd(w.dn,CUSOLVER_EIG_MODE_VECTOR,CUBLAS_FILL_MODE_LOWER,n,a.P,n,d,
                       m.alloc<double>(size),size,w.bad));
    w.check();++w.ops.factors;
    double one=1.,zero=0.;
    for(int h=0;h<2;++h){
        ok(cublasDgemm(w.h,CUBLAS_OP_N,CUBLAS_OP_N,n,n,n,&one,h?a.S:a.U,n,a.P,n,&zero,t,n));
        ok(cublasDgemm(w.h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,n,&one,a.P,n,t,n,&zero,q,n));
        extract<<<blocks(n*n),256>>>(a,q,h?a.v:a.u,h,w.bad);
    }
    margins<<<blocks(n),256>>>(p,g,a,offset);
    w.ops.kernel_launches+=4;w.check();
}
struct Scale {double largest,trace,sigma,primal,dual,err,previous,best;int stalls;};
struct Step {
    Scale *s;
    double *diag,*D,*w,*base,*r,*t,*x,*bx,*bz,*rhs,*price,*inv;
    Step(Work &z,Grid g):s(z.mem.alloc<Scale>(1,true)),diag(z.vec(g.n)),D(z.vec(g.n)),
        w(z.vec(g.n,true)),base(z.vec(g.n,true)),r(z.vec(g.n)),t(z.vec(g.n)),x(z.vec(g.n)),
        bx(z.vec(g.n,true)),bz(z.vec(g.n,true)),rhs(z.vec(g.m)),price(z.vec(g.m)),inv(z.vec(g.m*g.m)){}
};
__global__ void spectrum(Grid g,Axis a,Axis b,Step p){
    int k=int(idx());if(k>=g.n)return;
    int i=k%g.a,j=k/g.a;
    double d=p.diag[k]=fma(a.u[i],b.u[j],a.v[i]+b.v[j]);
    merit::maximum(&p.s->largest,d);
    atomicAdd(&p.s->trace,d);
}
__global__ void init(Scale *s,int n,int *bad){
    s->sigma=n/s->trace;
    if(!(s->sigma>0.&&isfinite(s->sigma)&&s->largest>0.))reject(bad);
    s->previous=INFINITY;
}
__global__ void resolvent(Step p,int n,int *bad){
    int k=int(idx());if(k>=n)return;
    double d=p.diag[k];
    if(!(isfinite(d)&&d>=-1.e-9*p.s->largest))return reject(bad);
    p.D[k]=1./fma(p.s->sigma,fmax(0.,d),1.);
}
// The equality Schur matrix is diagonal plus a rectangular cross block
// and its transpose. Add the projector onto the one-dimensional price gauge.
__global__ void schur(Grid g,Axis a,Axis b,Step p,double *G){
    int k=int(idx());if(k>=g.m*g.m)return;
    int i=k%g.m,j=k/g.m;double t=0.;
    if(i==j){
        if(i<g.a)for(int h=0;h<g.b;++h)t+=p.D[i+g.a*h]*b.rows[h]*b.rows[h];
        else for(int h=0;h<g.a;++h)t+=p.D[h+g.a*(i-g.a)]*a.rows[h]*a.rows[h];
    }else if(i>=g.a&&j<g.a)t=p.D[j+g.a*(i-g.a)]*a.rows[j]*b.rows[i-g.a];
    double y=i<g.a?a.rows[i]:-b.rows[i-g.a],z=j<g.a?a.rows[j]:-b.rows[j-g.a];
    G[k]=t+y*z/g.m;p.inv[k]=i==j?1.:0.;
}
__global__ void input(Model model,Grid g,Step p){
    int k=int(idx());if(k<g.n)p.x[k]=fma(-p.s->sigma,model.c[g.id[k]],p.w[k]);
}
__global__ void difference(Grid g,Axis a,Axis b,Step p){
    int h=blockIdx.x;double v=0.;
    if(h<g.a){
        for(int j=threadIdx.x;j<g.b;j+=256){
            int k=h+g.a*j;v=fma(p.r[k]*p.D[k],b.rows[j],v);
        }
    }else for(int i=threadIdx.x;i<g.a;i+=256){
        int k=i+g.a*(h-g.a);v=fma(p.r[k]*p.D[k],a.rows[i],v);
    }
    v=flow::sum(v);
    if(!threadIdx.x)p.rhs[h]=(h<g.a?a.rhs[h]:b.rhs[h-g.a])-v;
}
__global__ void back(Grid g,Axis a,Axis b,Step p){
    int k=int(idx());if(k>=g.n)return;
    int i=k%g.a,j=k/g.a;
    p.r[k]=p.D[k]*(p.r[k]+p.price[i]*b.rows[j]+a.rows[i]*p.price[g.a+j]);
}
__global__ void reflect(Model model,Grid g,Step p,Point out,double theta,bool measure){
    int k=int(idx());if(k>=g.n)return;
    int j=g.id[k];double x=p.x[k],w=p.w[k],v=2.*x-w;
    double b=project(v,model.l[j],model.u[j]),z=(b-v)/p.s->sigma;
    p.w[k]=fma(theta,p.base[k],(1.-theta)*(2.*b-v));
    if(measure){
        out.x[j]=b;out.z[j]=z;
        double dx=b-p.bx[k],dz=z-p.bz[k];
        atomicAdd(&p.s->primal,dx*dx);atomicAdd(&p.s->dual,dz*dz);
        merit::maximum(&p.s->err,b-x);
    }
}
__global__ void recover(Model model,Grid g,Axis a,Axis b,Step p,Point out){
    int i=int(idx());if(i>=g.m)return;
    double y=0.;
    if(i<g.a)for(int j=0;j<g.a;++j)y=fma(a.P[i+g.a*j],p.price[j],y);
    else for(int j=0;j<g.b;++j)y=fma(b.P[i-g.a+g.b*j],p.price[g.a+j],y);
    int h=g.row[i];out.y[h]=y/(model.A.values[model.A.row_ptr[h]]*p.s->sigma);
}
__global__ void adapt(Scale *s,double tol,int *check,int epoch){
    *check=s->err<=tol&&s->err<=.5*s->previous;
    if(*check)s->previous=s->err;
    // At the old handoff and every eight long epochs, test the
    // original solution. Stop extending after three stagnant windows.
    if(epoch>=95&&(epoch-95)%8==0){
        if(epoch==95||s->err<.95*s->best){s->best=s->err;s->stalls=0;}
        else ++s->stalls;
        *check=s->stalls>=3||!isfinite(s->err)?-1:1;
    }
    double next=s->dual>0.?sqrt(s->primal/s->dual):4.*s->sigma;
    double ratio=project(next/s->sigma,.25,4.);
    s->sigma=project(s->sigma*sqrt(ratio),1.e-4/s->largest,1.e9/s->largest);
    s->primal=s->dual=s->err=0.;
}
__global__ void restart(Grid g,Step p,Point out){
    int k=int(idx());if(k>=g.n)return;
    int j=g.id[k];p.bx[k]=out.x[j];p.bz[k]=out.z[j];
    p.w[k]=p.base[k]=fma(p.s->sigma,p.bz[k],p.bx[k]);
}
bool run(Work &w,Model model,Point out,double tol,std::function<bool()> &accept,size_t &restarts){
    Grid g{};
    if(!topology(w,model,g))return false;
    int n=g.n,m=g.m,N=blocks(n),M=blocks(m);
    auto h=w.mem.alloc<Pivot>(1,true);
    Axis a(w,g.a),b(w,g.b);
    incidence<<<M,256>>>(model,g,w.bad);
    pivot<<<n,256>>>(model.Q,g,h,false);
    pivot<<<n,256>>>(model.Q,g,h,true);
    factors<<<blocks(g.a*g.a),256>>>(model.Q,g,h,a,false);
    factors<<<blocks(g.b*g.b),256>>>(model.Q,g,h,b,true);
    order<<<b.n,256>>>(b);
    verify<<<n,256>>>(model.Q,g,h,a,b,w.bad);
    w.ops.kernel_launches+=7;
    if(read_control(w.bad))return false;
    w.dense();
    diagonalize(w,model,g,a,0);diagonalize(w,model,g,b,g.a);
    Step p(w,g);
    spectrum<<<N,256>>>(g,a,b,p);init<<<1,1>>>(p.s,n,w.bad);
    w.ops.kernel_launches+=2;w.check();
    auto check=w.mem.alloc<int>(1);
    DenseStep solve(w,m);
    const double one=1.,zero=0.;
    auto transform=[&](bool forward){
        auto left=forward?CUBLAS_OP_T:CUBLAS_OP_N,right=forward?CUBLAS_OP_N:CUBLAS_OP_T;
        ok(cublasDgemm(w.h,left,CUBLAS_OP_N,g.a,g.b,g.a,&one,a.P,g.a,
                       forward?p.x:p.r,g.a,&zero,p.t,g.a));
        ok(cublasDgemm(w.h,CUBLAS_OP_N,right,g.a,g.b,g.b,&one,p.t,g.a,
                       b.P,g.b,&zero,forward?p.r:p.x,g.a));
    };
    for(int epoch=0;epoch<192&&w.live();++epoch){
        if(epoch){restart<<<N,256>>>(g,p,out);++w.ops.kernel_launches;++restarts;}
        resolvent<<<N,256>>>(p,n,w.bad);
        schur<<<blocks(m*m),256>>>(g,a,b,p,solve.L);
        w.ops.kernel_launches+=2;w.check();
        solve.chol(m,solve.L);solve.apply(m,solve.L,p.inv,m);w.check();
        int length=epoch<4?16:epoch<16?32:64;
        if(epoch>=96)length=128<<std::min(3,(epoch-96)/8);
        int count=std::min(length,w.limit-int(w.ops.steps));
        for(int k=0;k<count;++k){
            input<<<N,256>>>(model,g,p);transform(true);
            difference<<<m,256>>>(g,a,b,p);
            solve.mv(m,p.inv,p.rhs,p.price,false,1.,0.);
            back<<<N,256>>>(g,a,b,p);transform(false);
            reflect<<<N,256>>>(model,g,p,out,1./(k+2.),k+1==count);
            w.hpr_step();++w.ops.a_calls;++w.ops.at_calls;
            ++w.ops.q_calls;w.ops.kernel_launches+=4;
        }
        recover<<<M,256>>>(model,g,a,b,p,out);
        adapt<<<1,1>>>(p.s,tol,check,epoch);w.ops.kernel_launches+=2;
        int decision=read_control(check);
        if(decision&&accept())return true;
        if(decision<0)return false;
    }
    return false;
}
}
namespace gd {
bool cartesian(const Model& p,Point out,double tol,double seconds,int steps,CCDeviceStats &ops,
               size_t &restarts,std::function<bool()> accept){
    reduced::Work w(ops,steps+int(ops.steps),seconds);
    return reduced::cart::run(w,p,out,tol,accept,restarts);
}
}
