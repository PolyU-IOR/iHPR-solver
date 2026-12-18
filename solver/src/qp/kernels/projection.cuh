#pragma once
// The dual of a positive diagonal box QP with equality rows is smooth.
// Opposite inequalities defining the same equality may be coalesced.
namespace gd::reduced::projection {
struct Row {int r,s;double scale;};
__device__ double orientation(Model p,int i){return isfinite(p.AL[i])?1.:-1.;}
__device__ double rhs(Model p,int i){return isfinite(p.AL[i])?p.AL[i]:-p.AU[i];}
__global__ void identify(Model p,Row *rows,int *count,int *bad){
    int i=int(idx());if(i>=int(p.A.nrow))return;
    if(!degree(p.A,i)||!isfinite(rhs(p,i)))return reject(bad);
    int mate=-1;
    if(p.AL[i]!=p.AU[i]){
        if(isfinite(p.AL[i])&&isfinite(p.AU[i]))return reject(bad);
        Mat a=p.A;
        for(int j=0;j<int(a.nrow);++j){
            if(j==i||degree(a,i)!=degree(a,j)||rhs(p,i)!=-rhs(p,j)||
               (isfinite(p.AL[j])&&isfinite(p.AU[j])))continue;
            double sign=-orientation(p,i)*orientation(p,j);
            auto u=a.row_ptr[i],v=a.row_ptr[j];
            while(u<a.row_ptr[i+1]&&a.col_ind[u]==a.col_ind[v]&&a.values[u]==sign*a.values[v]){
                ++u;++v;
            }
            if(u==a.row_ptr[i+1]){
                if(mate>=0)return reject(bad);
                mate=j;
            }
        }
        if(mate<0)return reject(bad);
        if(mate<i)return;
    }
    rows[atomicAdd(count,1)]={i,mate,0.};
}
struct Data {
    int m,n;Row *rows;
    double *B,*G,*q,*t,*x,*b,*y,*f,*dy,*dt,*aux;
    Data(Work &w,int r,int c,Row *h):m(r),n(c),rows(h),
        B(w.vec(m*n,true)),G(w.vec(m*n)),q(w.vec(n)),t(w.vec(n)),x(w.vec(n)),
        b(w.vec(m)),y(w.vec(m)),f(w.vec(m)),dy(w.vec(m)),dt(w.vec(n)),aux(w.vec(32)){}
};
__global__ void roots(Model p,Data a,int *bad){
    int j=int(idx());if(j>=a.n)return;
    if(degree(p.Q,j)!=1||p.Q.col_ind[p.Q.row_ptr[j]]!=size_t(j)||!(diag(p,j)>0.))
        return reject(bad);
    a.q[j]=sqrt(diag(p,j));
}
__global__ void normalize(Model p,Data a,Point warm,int *bad){
    int i=blockIdx.x,r=a.rows[i].r,s=a.rows[i].s;
    Mat A=p.A;double g=0.;
    for(auto h=A.row_ptr[r]+threadIdx.x;h<A.row_ptr[r+1];h+=256){
        double z=A.values[h]/a.q[A.col_ind[h]];g=fma(z,z,g);
    }
    double weight=1./sqrt(flow::sum(g)),d=orientation(p,r);
    if(!(weight>0.&&isfinite(weight)))return reject(bad);
    for(auto h=A.row_ptr[r]+threadIdx.x;h<A.row_ptr[r+1];h+=256){
        int j=int(A.col_ind[h]);a.B[j*a.m+i]=d*weight*A.values[h]/a.q[j];
    }
    if(!threadIdx.x){
        a.rows[i].scale=weight;a.b[i]=rhs(p,r)*weight;
        a.y[i]=(d*warm.y[r]-(s<0?0.:orientation(p,s)*warm.y[s]))/weight;
    }
}
__global__ void box(Model p,Data a,Point out){
    int j=int(idx());
    if(j<a.m){
        auto h=a.rows[j];double y=a.y[j]*h.scale;
        out.y[h.r]=orientation(p,h.r)*(h.s<0?y:fmax(0.,y));
        if(h.s>=0)out.y[h.s]=orientation(p,h.s)*fmax(0.,-y);
    }
    if(j>=a.n)return;
    double q=a.q[j],t=a.t[j]-=p.c[j]/q;
    double x=out.x[j]=project(t/q,p.l[j],p.u[j]);
    double z=q*((a.x[j]=x*q)-t);
    out.z[j]=x==p.l[j]?x==p.u[j]?z:fmax(0.,z):x==p.u[j]?fmin(0.,z):0.;
}
__global__ void residual(Data a){
    int i=int(idx());if(i>=a.m)return;
    double v=a.f[i]-=a.b[i];a.dy[i]=-v;
    merit::maximum(a.aux,v/(a.rows[i].scale+fabs(a.b[i])));
    merit::maximum(a.aux+1,v);
}
__global__ void restrict_face(Model p,Data a,Point out){
    int i=int(idx());if(i>=a.m*a.n)return;
    int j=i/a.m;double x=out.x[j];
    a.G[i]=x>p.l[j]&&x<p.u[j]?a.B[i]:0.;
}
__global__ void damp(double *S,Data a){
    int i=int(idx());if(i<a.m)S[i*(a.m+1)]+=fmax(1.e-13,fmin(1.e-3,.001*a.aux[1]));
}
__global__ void search(Model p,Data a){
    int j=int(idx()),k=blockIdx.y;double z=0.;
    if(j<a.n){
        double t=a.t[j]+ldexp(a.dt[j],-k),q=a.q[j],x=a.x[j];
        double d=q*project(t/q,p.l[j],p.u[j])-x;
        z=(t-x-.5*d)*d;
    }
    z=flow::sum(z);
    if(!threadIdx.x)atomicAdd(a.aux+2+k,z);
}
__global__ void advance(Data a,int *code){
    int i=int(idx());
    if(i<a.m&&*code>=0)a.y[i]+=ldexp(a.dy[i],-*code);
}
__global__ void derivative(Data a){
    int i=int(idx());double z=warp_add(i<a.m?a.f[i]*a.dy[i]:0.);
    if(threadIdx.x%32==0)atomicAdd(a.aux,z);
}
bool fit(Work &w,Model p,Point warm,Point out,double tol,std::function<bool()> &accept){
    int n=int(p.Q.ncol),r=int(p.A.nrow),G=blocks(n);
    auto rows=w.mem.alloc<Row>(r);auto code=w.mem.alloc<int>(1,true);
    identify<<<blocks(r),256>>>(p,rows,code,w.bad);++w.ops.kernel_launches;
    int m=read_control(code);if(!m||read_control(w.bad))return false;
    Data a(w,m,n,rows);
    roots<<<G,256>>>(p,a,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad))return false;
    normalize<<<m,256>>>(p,a,warm,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad))return false;
    w.dense();
    DenseStep factor(w,m);
    double one=1.,zero=0.;
    for(int k=0;k<96&&w.live();++k){
        ihpr_time::Span iteration_time(ihpr_time::Newton);
        cuda_ok(cudaMemsetAsync(a.aux,0,32*sizeof(double)));
        factor.mv(n,a.B,a.y,a.t,true,1.,0.);
        box<<<G,256>>>(p,a,out);
        factor.mv(n,a.B,a.x,a.f,false,1.,0.);
        residual<<<blocks(m),256>>>(a);
        merit::converged<<<1,1>>>(a.aux,tol,code);
        w.ops.kernel_launches+=3;++w.ops.a_calls;++w.ops.at_calls;
        ++w.ops.steps;++w.ops.trials;++w.ops.corrections;
        if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
        if((read_control(code)||k==95)&&accept())return true;
        if(!w.live()||k==95)return false;
        restrict_face<<<blocks(n*m),256>>>(p,a,out);
        ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,m,n,&one,a.G,m,&zero,factor.L,m));
        damp<<<blocks(m),256>>>(factor.L,a);w.ops.kernel_launches+=2;
        factor.chol(m,factor.L);factor.apply(m,factor.L,a.dy);w.check();
        factor.mv(n,a.B,a.dy,a.dt,true,1.,0.);++w.ops.at_calls;
        cuda_ok(cudaMemsetAsync(a.aux,0,2*sizeof(double)));
        derivative<<<blocks(m),256>>>(a);
        search<<<dim3(G,30),256>>>(p,a);
        merit::select_step<<<1,1>>>(a.aux,30,code);
        advance<<<blocks(m),256>>>(a,code);
        w.ops.kernel_launches+=4;
        if(read_control(code)<0)return false;
    }
    return false;
}
}
