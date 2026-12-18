#pragma once
#include "structured/resource.cuh"
#include "normal.cuh"

namespace gd::reduced::flow {
// Dense backend for the centered lift and the graph s = A*x.
// Leading k columns are the nonlinear gradients, the others are A'.
__global__ void variables(Model p,Resources a){
    int i=int(idx());if(i>=a.n)return;
    auto b=a.box;
    b.lo[i]=p.l[i];b.hi[i]=p.u[i];b.g[i]=p.c[i];
    b.x[i]=project(0.,b.lo[i],b.hi[i]);
    double d=0.;
    for(size_t t=p.Q.row_ptr[i];t<p.Q.row_ptr[i+1];++t){
        int j=int(p.Q.col_ind[t]);
        if(i==j)d=p.Q.values[t];
        b.K[i*a.n+j]=p.Q.values[t];
    }
    a.it.base[i]=d>0.?d:1.;
}
__global__ void equations(Model p,Resources a){
    int h=blockIdx.x;
    bool qc=h<a.k;
    int i=qc?h:h-a.k;
    int offset=h*a.n;
    Mat A=qc?p.qc.linear:p.A;
    double v=0.,x=0.;
    for(size_t t=A.row_ptr[i]+threadIdx.x;t<A.row_ptr[i+1];t+=256){
        int j=int(A.col_ind[t]);
        double f=A.values[t];
        (qc?a.A:a.G)[offset+j]=f;
        v+=f*f/a.it.base[j];
        x=fma(f,a.box.x[j],x);
    }
    if(qc){
        Mat d=p.qc.diagonal;
        for(size_t t=d.row_ptr[h]+threadIdx.x;t<d.row_ptr[h+1];t+=256){
            int j=int(d.col_ind[t]);
            double u=(a.D[offset+j]=d.values[t])/a.it.base[j];
            v=fma(u,u,v);
        }
    }
    v=sum(v);x=sum(x);
    double unit=v>0.?1./v:1.;
    if(qc){
        unit=sqrt(unit);
        if(!threadIdx.x){
            a.cone[h].unit=unit;a.cone[h].b=unit*p.qc.offset[h];
        }
        for(int j=offset+threadIdx.x;j<offset+a.n;j+=256){
            a.A[j]*=unit;a.D[j]*=unit;
        }
    }else if(!threadIdx.x){
        int j=i+a.n;
        a.box.g[j]=0.;
        a.box.lo[j]=p.AL[i];a.box.hi[j]=p.AU[i];
        a.box.x[j]=project(x,p.AL[i],p.AU[i]);
        a.it.base[j]=unit;
    }
}
__global__ void curved(Resources a,double *L){
    int j=int(idx());if(j>=a.n)return;
    double v=0.;
    for(int h=0;h<a.k;++h)v=fma(a.cone[h].mu,a.D[h*a.n+j],v);
    L[j*(a.n+1)]+=v;
}
__global__ void regularize(Resources a,int m,double *S){
    int i=int(idx());if(i>=m)return;
    S[i*(m+1)]+=1./(i<a.k?a.cone[i].rho:a.it.d[a.n+i-a.k]);
}
__global__ void dual_rhs(Resources a,int m){
    int h=int(idx());if(h>=m)return;
    if(h>=a.k)a.rhs[h]=-a.box.x[a.n+h-a.k];
    else{
        auto c=a.cone[h];a.rhs[h]=c.f+.5*(c.h0+c.h1);
    }
}
__global__ void directions(Resources a,int m){
    int i=int(idx());
    if(i<a.n)a.it.r[i]=a.delta[i]+(a.it.a[i]-a.box.x[i]);
    if(i<a.k)a.cone[i].hat=a.rhs[i];
    else if(i<m){
        int j=a.n+i-a.k;
        a.it.r[j]=a.rhs[i]/a.it.d[j];
    }
}
bool full(Work &w,Model p,Point out,std::function<bool()> &accept){
    int n=int(p.Q.ncol),l=int(p.A.nrow-p.qc.cone_dim),k=int(p.qc.count),m=l+k;
    if(w.trace)fprintf(stderr,"Dense lifted HPR %d, %d linear and %d quadratic\n",n,l,k);
    w.dense();
    System s{};s.n=n;s.m=m;s.l=l;s.k=k;
    Resources a(w,s,l);
    Box b=a.box;
    b.K=a.box.K=w.vec(n*n,true);
    auto E=a.G+k*n;
    if(k){
        cuda_ok(cudaMemsetAsync(a.A,0,k*n*sizeof(double)));
        cuda_ok(cudaMemsetAsync(a.D,0,k*n*sizeof(double)));
    }
    if(l)cuda_ok(cudaMemsetAsync(E,0,l*n*sizeof(double)));
    variables<<<blocks(n),256>>>(p,a);
    equations<<<m,256>>>(p,a);w.ops.kernel_launches+=2;
    DenseStep op(w,n,m);
    Box original=b;original.n=n;
    int N=blocks(n),M=blocks(m),G=blocks(b.n);
    double eps=.25,minus=-1.,one=1.,zero=0.;
    auto trsv=[&](cublasOperation_t trans){
        ok(ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(w.h,CUBLAS_FILL_MODE_LOWER,trans,CUBLAS_DIAG_NON_UNIT,n,op.L,n,a.delta,1); }));
        ++w.ops.solves;
    };
    Search search(w,a);
    ihpr_console::observe("HPR",w.ops.steps-w.ops.corrections);
    for(int epoch=0;epoch<40&&w.live();++epoch){
        if(auto c=ihpr_console::active; c&&epoch==1)
            c->restart(w.ops.steps-w.ops.corrections,"dense metric");
        bool corrected=false;
        metric<<<G,256>>>(b,a.it,eps);
        matrix<<<blocks(n*n),256>>>(original,a.it,op.L);
        if(k){
            center<<<k,256>>>(a,eps,!epoch);
            curved<<<N,256>>>(a,op.L);
            w.ops.kernel_launches+=2;
        }
        op.chol(n,op.L);
        cuda_ok(cudaMemcpyAsync(op.Y,a.G,m*n*sizeof(double),cudaMemcpyDeviceToDevice));
        ok(ihpr_time::measure(ihpr_time::Linear,[&]{
            return cublasDtrsm(w.h,CUBLAS_SIDE_LEFT,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_N,
                               CUBLAS_DIAG_NON_UNIT,n,m,&one,op.L,n,op.Y,n);
        },m));
        w.ops.solves+=m;
        ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,m,n,&one,op.Y,n,&zero,op.S,m));
        regularize<<<M,256>>>(a,m,op.S);
        op.chol(m,op.S);
        w.ops.kernel_launches+=3;
        for(int j=0;j<2&&w.live();++j){
            double theta=j?.25:2./3.;
            rhs<<<N,256>>>(a,true);
            ok(cublasDsymv(w.h,CUBLAS_FILL_MODE_LOWER,n,&minus,b.K,n,a.it.a,1,&one,a.delta,1));
            if(l)op.mv(l,E,b.z+n,a.delta);
            trsv(CUBLAS_OP_N);
            dual_rhs<<<M,256>>>(a,m);
            if(l)op.mv(l,E,a.it.a,a.rhs+k,true);
            op.mv(m,op.Y,a.delta,a.rhs,true);
            op.apply(m,op.S,a.rhs);
            op.mv(m,op.Y,a.rhs,a.delta,false,-1.);
            trsv(CUBLAS_OP_T);
            directions<<<blocks(std::max(n,m)),256>>>(a,m);
            w.ops.kernel_launches+=3;++w.ops.q_calls;
            if(!j&&epoch>=2){
                ihpr_time::Span trial(ihpr_time::Newton,0);
                ++ihpr_time::work.newton_trials;
                if(search.try_step(op,a)){
                    corrected=true;
                    ++trial.total.calls;
                    ++w.ops.steps;++w.ops.corrections;
                    break;
                }
            }
            halpern<<<G,256>>>(b,a.it,theta);
            if(k){
                project_price<<<k,256>>>(a,theta,j,w.bad);
                ++w.ops.kernel_launches;
            }
            ++w.ops.kernel_launches;w.hpr_step();
        }
        w.check();
        if(epoch>=1){
            cuda_ok(cudaMemcpyAsync(out.x,b.x,n*sizeof(double),cudaMemcpyDeviceToDevice));
            cuda_ok(cudaMemcpyAsync(out.z,b.z,n*sizeof(double),cudaMemcpyDeviceToDevice));
            lift<<<M,256>>>(p,s,a,out,w.bad);
            ++w.ops.kernel_launches;
            w.check();
            if(accept()){w.ops.corrected=corrected;return true;}
        }
        eps=std::max(1e-8,eps*.5);
    }
    return false;
}
}
