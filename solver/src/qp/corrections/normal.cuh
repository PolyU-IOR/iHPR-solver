#pragma once
namespace gd::reduced::flow {
// Signed natural coordinates of the interval and scalar quadratic prices.
// Every trial starts at the same HPR anchor, including the zero-step restore.
__global__ void retract(Resources a,double t){
    int i=int(idx());
    if(i<a.box.n){
        auto m=a.it;auto b=a.box;
        double v=fma(t,(1.+m.d[i]/m.base[i])*m.r[i],m.a[i]-m.b[i]/m.base[i]);
        double x=b.x[i]=t?project(v,b.lo[i],b.hi[i]):m.a[i];
        b.z[i]=t?m.base[i]*(x-v):m.b[i];
    }
    if(i<a.k){
        auto& c=a.cone[i];
        double u=c.ratio;
        if(t)u=fma(t,(1.+1./c.rho)*(c.hat-fmax(0.,u)),u);
        c.lambda=fmax(0.,u);c.slack=fmax(0.,-u);
    }
}
__global__ void constraint(Resources a,double *err){
    int h=blockIdx.x;
    double b=0.;
    for(int j=threadIdx.x;j<a.n;j+=256){
        int i=h*a.n+j;
        double x=a.box.x[j];
        b=fma(fma(.5*a.D[i],x,a.A[i]),x,b);
    }
    b=sum(b);
    if(!threadIdx.x)err[h]=b+a.cone[h].b+a.cone[h].slack;
}
__global__ void normal(Resources a,double *r){
    int j=int(idx());if(j>=a.n)return;
    double x=a.box.x[j],v=r[j]+a.box.g[j]-a.box.z[j];
    for(int h=0;h<a.k;++h){
        int i=h*a.n+j;
        v=fma(fma(a.D[i],x,a.A[i]),a.cone[h].lambda,v);
    }
    r[j]=v;
}
template<bool affine_product=false>
__global__ void decrease(Resources a,double *r,double *base,int *ok,double t,bool trace){
    double f=0.;
    for(int i=threadIdx.x;i<a.box.n+a.k;i+=256){
        double v=r[i],w=1.;
        if(i<a.n)w=1./a.it.base[i];
        else if(i<a.box.n){if(affine_product)v-=a.box.x[i];w=a.it.base[i];}
        f=fma(w*v,v,f);
    }
    f=sum(f);
    if(!threadIdx.x){
        if(!t)*base=f;
        *ok=!!t&&isfinite(f)&&f<(1.-.01*t)*(*base);
        if(trace&&(!t||*ok))printf("Normal alpha %.5g merit %.8g\n",t,f);
    }
}
struct Search {
    Work& w;
    double *r,*base;
    int *okstep;
    Search(Work &work,Resources a):w(work),r(w.vec(a.box.n+a.k)),
        base(w.vec(1)),okstep(w.mem.alloc<int>(1)){}
    bool try_step(DenseStep &op,Resources a){
        int n=a.n,l=a.box.n-n,k=a.k,G=blocks(std::max(a.box.n,k));
        double one=1.,zero=0.;
        auto E=a.G+k*n;
        auto merit=[&](double t){
            if(t){retract<<<G,256>>>(a,t);w.ops.kernel_launches++;w.ops.projections++;}
            ok(cublasDsymv(w.h,CUBLAS_FILL_MODE_LOWER,n,&one,a.box.K,n,a.box.x,1,&zero,r,1));
            ++w.ops.q_calls;
            if(l){
                op.mv(l,E,a.box.z+n,r,false,-1.);
                op.mv(l,E,a.box.x,r+n,true,1.,0.);
                ++w.ops.a_calls;++w.ops.at_calls;
            }
            normal<<<blocks(n),256>>>(a,r);
            if(k){constraint<<<k,256>>>(a,r+a.box.n);++w.ops.kernel_launches;}
            decrease<true><<<1,256>>>(a,r,base,okstep,t,w.trace);
            w.ops.kernel_launches+=2;
        };
        merit(0.);
        for(double t=1.;t>=1./128.&&w.live();t*=.5){
            merit(t);
            ++w.ops.trials;
            bool accepted=read_control(okstep);
            if(auto c=ihpr_console::active)c->trial(accepted?"yes":"no",t,t);
            if(accepted)return true;
        }
        retract<<<G,256>>>(a,0.);
        ++w.ops.kernel_launches;
        return false;
    }
};
}
