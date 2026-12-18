#pragma once
#include "network.cuh"

namespace gd::reduced::flow {
// The reduced resource rows are a'v + v'Dv/2 + b <= 0. No inverse of
// the original Hessian or assertion about the active resources is used.
struct Cone {
    double b,unit,lambda,slack;
    double beta,rho,mu,f,h0,h1,anchor0,anchor1,hat,ratio;
};
struct Resources {
    int n,k;
    Box box;
    Iter it;
    Cone *cone;
    double *A,*D,*G,*W,*tail,*inv,*delta,*S,*rhs;
    Resources(int dim,Box b,Iter iter):n(dim),k(0),box(b),it(iter),cone(nullptr),
        A(nullptr),D(nullptr),G(nullptr),W(nullptr),tail(nullptr),inv(nullptr),delta(nullptr),
        S(nullptr),rhs(nullptr){}
    Resources(Work &w,System s,int rows=0,bool sparse=false):n(s.n),k(s.k),box(w,n+rows,false),it(w,n+rows),
        cone(w.mem.alloc<Cone>(k,true)),A(sparse?nullptr:w.vec(n*k)),D(sparse?nullptr:w.vec(n*k)),G(sparse?nullptr:w.vec(n*(k+rows))),
        W(sparse?nullptr:w.vec(n*k)),tail(sparse?nullptr:w.vec(n*k)),inv(w.vec(n)),delta(w.vec(n)),S(sparse?nullptr:w.vec(k*k)),rhs(sparse?nullptr:w.vec(k+rows)){}
};
__device__ double sum(double a){
    __shared__ double tmp[8];
    int i=threadIdx.x;
    a=warp_add(a);
    if(!(i&31))tmp[i>>5]=a;
    __syncthreads();
    double y=warp_add((i&31)<8?tmp[i&31]:0.);
    y=__shfl_sync(0xffffffffu,y,0);
    __syncthreads();
    return y;
}
__global__ void assemble(Model p,System s,Resources a){
    int i=int(idx());if(i>=s.n*s.k)return;
    int j=i%s.n,h=i/s.n;
    double g=0.,d=0.;
    const double *price=s.price+h*s.m;
    if(s.pivot[j]<0){
        for(size_t u=p.AT.row_ptr[j];u<p.AT.row_ptr[j+1];++u){
            int r;
            double v=s.coef(p,int(u),r);
            if(r>=0)g=fma(v,price[r],g);
            if(r<-1){
                int q=-2-r;
                size_t t=p.qc.diagonal.row_ptr[q]+p.AT.col_ind[u]-p.row_cone_offsets[q]-2;
                d=fma(p.qc.diagonal.values[t],price[q+s.l],d);
            }
        }
    }
    a.A[i]=g;a.D[i]=d;
    if(!h){
        bool skip=s.pivot[j]>=0;
        double q=a.it.base[j]=skip?1.:diag(p,j);
        Box b=a.box;
        double c=b.g[j]=skip?0.:p.c[j];
        b.lo[j]=skip?-INFINITY:p.l[j];b.hi[j]=skip?INFINITY:p.u[j];
        b.x[j]=project(-c/q,b.lo[j],b.hi[j]);
        b.z[j]=fma(b.x[j],q,c);
    }
}
__global__ void normalize(System s,Resources a,int *bad){
    int h=blockIdx.x;
    double b=0.,norm=0.;
    for(int t=threadIdx.x;t<s.m;t+=256)b=fma(s.price[h*s.m+t],s.bias[t],b);
    for(int j=threadIdx.x;j<a.n;j+=256){
        int i=h*a.n+j;
        double q=a.it.base[j],d=a.D[i]/q;
        norm+=a.A[i]*a.A[i]/q+d*d;
    }
    b=sum(b);norm=sum(norm);
    double unit=1./sqrt(norm);
    if(!(unit>0.)||!isfinite(b*unit))return reject(bad);
    if(!threadIdx.x){
        a.cone[h].unit=unit;
        a.cone[h].b=b*unit;
    }
    for(int j=h*a.n+threadIdx.x;j<(h+1)*a.n;j+=256){
        a.A[j]*=unit;a.D[j]*=unit;
    }
}
// Centering at the anchor changes the lift but preserves its feasible set.
__global__ void center(Resources a,double eps,bool first){
    int h=blockIdx.x;auto& c=a.cone[h];
    double f=0.;
    for(int j=threadIdx.x;j<a.n;j+=256){
        int i=h*a.n+j;
        double x=a.it.a[j];
        a.G[i]=fma(a.D[i],x,a.A[i]);
        f=fma(fma(.5*a.D[i],x,a.A[i]),x,f);
        a.tail[i]=0.;
    }
    f=sum(f)+c.b;
    if(!threadIdx.x){
        c.f=f;
        if(first)c.slack=fmax(0.,-f);
        double t=c.slack-c.lambda,e=eps*(1.+fabs(t));
        c.rho=1e-8+weight(t,e);
        c.mu=fmax(1e-12,.5*(hypot(2.*e,t)-t));
        c.beta=c.mu/c.rho;
        c.ratio=c.lambda-c.slack;
        double u=c.lambda/c.rho;
        c.anchor0=u-c.slack-c.beta;c.anchor1=u-c.slack+c.beta;
        c.h0=u+c.slack+c.beta;c.h1=u+c.slack-c.beta;
    }
}
__global__ void diagonal(Resources a){
    int j=int(idx());if(j>=a.n)return;
    double c=a.it.base[j]+a.it.d[j];
    for(int h=0;h<a.k;++h)c=fma(a.cone[h].mu,a.D[h*a.n+j],c);
    a.inv[j]=1./c;
    for(int i=j;i<a.k*a.n;i+=a.n)a.W[i]=a.G[i]*a.inv[j];
}
__global__ void schur(Resources a){
    int r=blockIdx.x,t=blockIdx.y;if(r<t)return;
    double v=0.;
    for(int j=threadIdx.x;j<a.n;j+=256)v=fma(a.G[r*a.n+j],a.W[t*a.n+j],v);
    v=sum(v);
    if(!threadIdx.x)a.S[r*a.k+t]=r==t?v+1./a.cone[r].rho:v;
}
// At most 16 residual constraints. Cholesky is reused for both HPR steps.
__global__ void factor(Resources a,int *bad){
    int k=a.k;double *L=a.S;
    for(int r=0;r<k;++r)for(int t=0;t<=r;++t){
        double v=L[r*k+t];
        for(int j=0;j<t;++j)v=fma(-L[r*k+j],L[t*k+j],v);
        if(t==r&&!(v>0.))return reject(bad);
        L[r*k+t]=t==r?sqrt(v):v/L[t*k+t];
    }
}
__global__ void rhs(Resources a,bool dense=false){
    int j=int(idx());if(j>=a.n)return;
    auto b=a.box;auto m=a.it;
    double v=fma(m.d[j],b.x[j]-m.a[j],b.z[j]-b.g[j])-(dense?0.:m.a[j]*m.base[j]);
    for(int h=0;h<a.k;++h){
        auto c=a.cone[h];int i=h*a.n+j;
        v=fma(.5*c.rho*sqrt(2.*c.beta*a.D[i]),a.tail[i],v);
    }
    a.delta[j]=v;
}
__global__ void border(Resources a){
    int h=blockIdx.x;double v=0.;
    for(int j=threadIdx.x;j<a.n;j+=256)v=fma(a.W[h*a.n+j],a.delta[j],v);
    v=sum(v);
    if(!threadIdx.x){
        auto c=a.cone[h];a.rhs[h]=v+c.f+.5*(c.h0+c.h1);
    }
}
__global__ void solve_border(Resources a){
    int k=a.k;auto v=a.rhs;auto L=a.S;
    for(int i=0;i<k;++i){
        for(int j=0;j<i;++j)v[i]=fma(-L[i*k+j],v[j],v[i]);
        v[i]/=L[i*k+i];
    }
    for(int i=k-1;i>=0;--i){
        for(int j=i+1;j<k;++j)v[i]=fma(-L[j*k+i],v[j],v[i]);
        a.cone[i].hat=v[i]/=L[i*k+i];
    }
}
__global__ void direction(Resources a){
    int j=int(idx());if(j>=a.n)return;
    double v=a.delta[j];
    for(int h=0;h<a.k;++h)v=fma(-a.G[h*a.n+j],a.rhs[h],v);
    a.delta[j]=v*=a.inv[j];
    a.it.r[j]=v+(a.it.a[j]-a.box.x[j]);
}
// One anchored reflection, then complementary positive and negative shadows.
// h is their sum, with both terms in units of cone slacks.
__global__ void project_price(Resources a,double theta,bool last,int *bad){
    int h=blockIdx.x;auto &c=a.cone[h];
    double ell=c.hat/c.rho-.5*(c.h0+c.h1);
    double y0=theta*c.anchor0+(1.-theta)*(c.h0-2.*(c.beta-ell));
    double y1=theta*c.anchor1+(1.-theta)*(c.h1+2.*(c.beta+ell));
    double v=0.;
    for(int j=threadIdx.x;j<a.n;j+=256){
        int i=h*a.n+j;
        double w=a.tail[i]=(1.-theta)*fma(-2.*sqrt(2.*c.beta*a.D[i]),a.delta[j],a.tail[i]);
        v=fma(w,w,v);
    }
    double norm=hypot(y1,sqrt(sum(v)));
    double u=fmax(fabs(y0),norm);
    double ratio=norm>0.?y0/u:0.;
    if(!threadIdx.x){
        c.h0=u;c.h1=ratio*y1;
        if(last){
            double lambda=.25*c.rho*(u+y0+c.h1+y1),slack=.25*(u-y0+c.h1-y1);
            if(!isfinite(lambda)||!isfinite(slack))reject(bad);
            c.lambda=fmax(0.,lambda-slack);
            c.slack=fmax(0.,slack-lambda);
        }
    }
    if(!last)for(int i=h*a.n+threadIdx.x;i<(h+1)*a.n;i+=256)a.tail[i]*=ratio;
}
__global__ void variables(System s,Resources a,const double *state,Point out){
    int i=int(idx());if(i<s.n)out.x[i]=s.pivot[i]<0?a.box.x[i]:state[s.pivot[i]];
}
__device__ void price(Model p,Point out,int q,double y){
    Mat d=p.qc.diagonal;
    double *r=out.y+p.row_cone_offsets[q];
    double t=0.,b=0.;
    for(size_t u=d.row_ptr[q];u<d.row_ptr[q+1];++u){
        double x=out.x[d.col_ind[u]];
        t=fma(.5*d.values[u]*x,x,t);
        double z=r[2+u-d.row_ptr[q]]=-y*sqrt(.5*d.values[u])*x;
        b=__dadd_ru(b,__dmul_ru(z,z));
    }
    r[1]=.5*y*(1.-t);
    r[0]=__dsqrt_ru(__dadd_ru(b,__dmul_ru(r[1],r[1])));
}
__global__ void lift(Model p,System s,Resources a,Point out,int *bad){
    int i=int(idx());if(i>=s.m)return;
    double y=0.;
    if(!s.price){
        if(i<s.l){out.y[i]=a.box.z[a.n+i];return;}
        auto c=a.cone[i-s.l];y=c.unit*c.lambda;
    }else for(int h=0;h<s.k;++h)y=fma(s.price[h*s.m+i],a.cone[h].unit*a.cone[h].lambda,y);
    if(!isfinite(y)||y<0.)return reject(bad);
    if(i<s.l){out.y[i]=-s.sign(p,i)*y;return;}
    price(p,out,i-s.l,y);
}
bool optimize(Work &w,Model p,Point out,std::function<bool()> &accept){
    System s{};
    if(!detect(w,p,s))return false;
    Chain c(w,s);
    if(!substitute<true>(w,p,s,c))return false;
    if(w.trace)fprintf(stderr,"Condensed resource rows %d to %d\n",s.m,s.k);
    Resources a(w,s);
    int g=blocks(s.n),k=s.k;
    assemble<<<blocks(s.n*k),256>>>(p,s,a);
    normalize<<<k,256>>>(s,a,w.bad);
    w.ops.kernel_launches+=2;
    if(read_control(w.bad))return false;
    double eps=.25;
    for(int epoch=0;epoch<64&&w.live();++epoch){
        metric<<<g,256>>>(a.box,a.it,eps);
        center<<<k,256>>>(a,eps,!epoch);
        diagonal<<<g,256>>>(a);
        schur<<<dim3(k,k),256>>>(a);
        factor<<<1,1>>>(a,w.bad);
        ++w.ops.factors;w.ops.kernel_launches+=5;
        for(int j=0;j<2&&w.live();++j){
            double theta=j?.25:2./3.;
            rhs<<<g,256>>>(a);
            border<<<k,256>>>(a);
            solve_border<<<1,1>>>(a);
            direction<<<g,256>>>(a);
            halpern<<<g,256>>>(a.box,a.it,theta);
            project_price<<<k,256>>>(a,theta,j,w.bad);
            w.ops.kernel_launches+=6;w.hpr_step();++w.ops.solves;
        }
        if((epoch+1)%4==0&&w.ops.steps%2==0){
            if(read_control(w.bad)||!substitute<false>(w,p,s,c,a.box.x))return false;
            variables<<<g,256>>>(s,a,c.state,out);
            lift<<<blocks(s.m),256>>>(p,s,a,out,w.bad);
            normals<<<g,256>>>(p,out,w.bad);
            w.ops.kernel_launches+=3;
            if(read_control(w.bad))return false;
            if(accept())return true;
        }
        eps=std::max(1e-8,eps*.5);
    }
    return false;
}
}
