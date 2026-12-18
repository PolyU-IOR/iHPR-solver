#pragma once
// Weighted l1-regularized least squares with explicit residuals and epigraphs.
// Columns and rows can be permuted. Only the two-dimensional epigraph rows
// and the diagonal residual block must have this structure.
namespace gd::reduced::l1 {
struct Term {int t,pos,neg;double alpha,norm,lambda;};
struct Obs {int e,r;double root,scale,b;};
struct Data {
    int n,m,*eq,*active;
    Term *term;Obs *obs;
    double *u,*x,*v,*a,*g,*d,*ad;
    Data(Work &w,Model p):n(int(p.Q.ncol)),m(int(p.Q.nnz)),
        eq(w.mem.alloc<int>(n)),active(w.mem.alloc<int>(n)),
        term(w.mem.alloc<Term>(n,true)),obs(w.mem.alloc<Obs>(m)),
        u(w.vec(m)),x(w.vec(n,true)),v(w.vec(n,true)),a(w.vec(n)),
        g(w.vec(m)),d(w.vec(m)),ad(w.vec(n)){
        cuda_ok(cudaMemsetAsync(eq,-1,n*sizeof(int)));
    }
};
__global__ void detect(Model p,Data s,Point warm,int *bad){
    int j=int(idx());if(j>=s.n)return;
    if(p.l[j]!=-INFINITY||p.u[j]!=INFINITY)return reject(bad);
    auto h=p.AT.row_ptr[j];int len=degree(p.AT,j);
    if(degree(p.Q,j)){
        int k=int(p.Q.row_ptr[j]);
        if(degree(p.Q,j)!=1||p.Q.col_ind[k]!=size_t(j)||!(diag(p,j)>0.)||
           p.c[j]!=0.||len!=1)return reject(bad);
        int r=int(p.AT.col_ind[h]);
        if(!isfinite(p.AL[r])||p.AL[r]!=p.AU[r]||!p.AT.values[h]||
           atomicCAS(s.eq+r,-1,k)!=-1)return reject(bad);
        double root=sqrt(diag(p,j)),scale=root/p.AT.values[h];
        if(!isfinite(scale)||!scale)return reject(bad);
        s.obs[k]={j,r,root,scale,scale*p.AL[r]};s.u[k]=warm.y[r]/scale;
    }else if(p.c[j]!=0.){
        if(!(p.c[j]>0.)||len!=2)return reject(bad);
        Term a{};int w=-1;
        for(int i=0;i<2;++i){
            int r=int(p.AT.col_ind[h+i]);double d=p.AT.values[h+i];
            if(!d||degree(p.A,r)!=2||!(d>0.?(p.AL[r]==0.&&p.AU[r]==INFINITY):
                 (p.AU[r]==0.&&p.AL[r]==-INFINITY)))return reject(bad);
            auto z=p.A.row_ptr[r];z+=p.A.col_ind[z]==size_t(j);
            int k=int(p.A.col_ind[z]);double b=-p.A.values[z]/d;
            if(!isfinite(b)||!b||p.c[k]!=0.||degree(p.Q,k))return reject(bad);
            if(!i){w=k;a.alpha=b;}
            else if(k!=w||b!=-a.alpha)return reject(bad);
            (b>0.?a.pos:a.neg)=r;
        }
        if(atomicCAS(&s.term[w].t,0,j+1)!=0)return reject(bad);
        s.term[w].pos=a.pos;s.term[w].neg=a.neg;s.term[w].alpha=fabs(a.alpha);
    }
}
// Normalize columns of V = diag(sqrt(q)/D) C. A zero column is harmless.
__global__ void columns(Model p,Data s,int *bad){
    int j=int(idx());if(j>=s.n||p.c[j]!=0.||degree(p.Q,j))return;
    Term &a=s.term[j];
    if(!a.t)return reject(bad);
    double d=0.;
    for(auto h=p.AT.row_ptr[j];h<p.AT.row_ptr[j+1];++h){
        int r=int(p.AT.col_ind[h]),k=s.eq[r];
        if(k<0){if(r!=a.pos&&r!=a.neg)return reject(bad);continue;}
        double u=p.AT.values[h]*s.obs[k].scale;d=fma(u,u,d);
    }
    a.norm=d==0.?1.:sqrt(d);a.lambda=p.c[a.t-1]*a.alpha/a.norm;
    if(!isfinite(d)||!(a.lambda>0.&&isfinite(a.lambda)))reject(bad);
}
__device__ double shrink(double x,double t){return copysign(fmax(0.,fabs(x)-t),x);}
__global__ void transpose(Mat at,Data s,const double *u,double *a,double *ratio=nullptr){
    int j=int(idx()/32),lane=threadIdx.x%32;
    if(j>=s.n||!s.term[j].t)return;
    double z=0.;
    for(auto h=at.row_ptr[j]+lane;h<at.row_ptr[j+1];h+=32){
        int k=s.eq[at.col_ind[h]];
        if(k>=0)z=fma(at.values[h]*s.obs[k].scale,u[k],z);
    }
    z=warp_add(z)/s.term[j].norm;
    if(!lane){a[j]=z;if(ratio)merit::maximum(ratio,z/s.term[j].lambda);}
}
__global__ void seed(Data s,const double *ratio){
    int i=int(idx());if(i<s.m)s.u[i]*=.99/fmax(1.,*ratio);
}
__global__ void proximal(Data s,double sigma,int *count){
    int j=int(idx());if(j>=s.n||!s.term[j].t)return;
    double v=s.v[j]=shrink(fma(sigma,s.a[j],s.x[j]),sigma*s.term[j].lambda);
    if(v)s.active[atomicAdd(count,1)]=j;
}
__global__ void gradient(Mat a,Data s,double *norm){
    int i=blockIdx.x;auto b=s.obs[i];double z=0.;
    for(auto h=a.row_ptr[b.r]+threadIdx.x;h<a.row_ptr[b.r+1];h+=256){
        int j=int(a.col_ind[h]);
        if(j!=b.e)z=fma(a.values[h],s.v[j]/s.term[j].norm,z);
    }
    z=fma(b.scale,flow::sum(z),s.u[i]-b.b);
    if(!threadIdx.x){s.g[i]=z;s.d[i]=-z;merit::maximum(norm,z/(1.+fabs(b.b)));}
}
__global__ void gather(Mat at,Data s,double *V,int first){
    int h=blockIdx.x,j=s.active[first+h];
    for(auto a=at.row_ptr[j]+threadIdx.x;a<at.row_ptr[j+1];a+=256){
        int k=s.eq[at.col_ind[a]];
        if(k>=0)V[h*s.m+k]=at.values[a]*s.obs[k].scale/s.term[j].norm;
    }
}
__global__ void ridge(double *G,int n,double shift){
    int j=int(idx());if(j<n)G[(n+1)*j]+=shift;
}
__global__ void objective(Data s,double *sum){
    int i=int(idx());double a=i<s.m?s.g[i]*s.d[i]:0.,b=i<s.m?s.d[i]*s.d[i]:0.;
    a=warp_add(a);b=warp_add(b);
    if(threadIdx.x%32==0){atomicAdd(sum,a);atomicAdd(sum+1,b);}
}
// Exact piecewise quadratic increase beyond the first derivative. Evaluate
// dyadic step lengths in parallel without forming additional V products.
__global__ void search(Data s,double sigma,double *sum){
    int k=blockIdx.y,j=int(idx());double z=0.;
    if(j<s.n&&s.term[j].t){
        double t=ldexp(s.ad[j],-k),v=s.v[j];
        double next=shrink(fma(sigma,s.a[j]+t,s.x[j]),sigma*s.term[j].lambda);
        z=next*v>0.?.5*sigma*t*t:(next-v)*(next+v)*.5/sigma-v*t;
    }
    z=flow::sum(z);
    if(!threadIdx.x)atomicAdd(sum+2+k,z);
}
__global__ void advance(Data s,int power){
    int i=int(idx());if(i<s.m)s.u[i]+=ldexp(s.d[i],-power);
}
__global__ void recover(Model p,Data s,Point out){
    int j=int(idx());if(j>=s.n)return;
    if(j<s.m){
        auto e=s.obs[j];out.x[e.e]=(s.u[j]-s.g[j])/e.root;out.y[e.r]=e.scale*s.u[j];
    }
    out.z[j]=0.;
    auto a=s.term[j];if(!a.t)return;
    int t=a.t-1;double x=out.x[j]=s.v[j]/a.norm;out.x[t]=a.alpha*fabs(x);
    double c=p.c[t],d=project(s.a[j]*a.norm/a.alpha,-c,c);
    out.y[a.pos]=.5*(c+d)/entry(p.A,a.pos,t);
    out.y[a.neg]=.5*(c-d)/entry(p.A,a.neg,t);
}
// CG supplies an inexact descent direction when both dense factors are
// expensive. The full merit test below is identical for either solver.
struct CG {
    double *r,*p,*h,*dots;int *stop;
    CG(Work &w,int m):r(w.vec(m)),p(w.vec(m)),h(w.vec(m)),dots(w.vec(5)),
        stop(w.mem.alloc<int>(1)){}
};
__global__ void residual(Data s,CG c,bool init){
    int i=int(idx());double z=0.;
    if(i<s.m){
        if(init){c.r[i]=c.p[i]=-s.g[i];s.d[i]=0.;}
        else{
            double a=c.dots[0]/c.dots[1];
            s.d[i]=fma(a,c.p[i],s.d[i]);c.r[i]=fma(-a,c.h[i],c.r[i]);
        }
        z=c.r[i]*c.r[i];
    }
    z=warp_add(z);if(threadIdx.x%32==0)atomicAdd(c.dots+2,z);
}
__global__ void update(CG c,bool init,double eps){
    double *z=c.dots;
    if(init)z[4]=z[2];
    z[3]=init?0.:z[2]/z[0];z[0]=z[2];z[1]=z[2]=0.;
    *c.stop=!isfinite(z[0])||z[0]<=eps*z[4];
}
__global__ void direction(CG c,int m){
    int i=int(idx());if(i<m)c.p[i]=fma(c.dots[3],c.p[i],c.r[i]);
}
__global__ void product(Mat a,Data s,CG c,double sigma){
    int i=blockIdx.x;auto b=s.obs[i];double z=0.;
    for(auto h=a.row_ptr[b.r]+threadIdx.x;h<a.row_ptr[b.r+1];h+=256){
        int j=int(a.col_ind[h]);
        if(s.v[j])z=fma(a.values[h],s.ad[j]/s.term[j].norm,z);
    }
    z=fma(sigma*b.scale,flow::sum(z),c.p[i]);
    if(!threadIdx.x){c.h[i]=z;atomicAdd(c.dots+1,c.p[i]*z);}
}
bool fit(Work &w,Model p,Point warm,Point out,double tol,std::function<bool()> &accept){
    Data s(w,p);int m=s.m,n=s.n,G=blocks(n),M=blocks(m),W=blocks(n,8);
    auto code=w.mem.alloc<int>(1);
    auto aux=w.vec(32,true);
    detect<<<G,256>>>(p,s,warm,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad))return false;
    columns<<<G,256>>>(p,s,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad))return false;
    auto corr=[&](double *u,double *a,double *ratio=nullptr){
        transpose<<<W,256>>>(p.AT,s,u,a,ratio);++w.ops.kernel_launches;++w.ops.at_calls;
    };
    corr(s.u,s.a,aux);
    seed<<<M,256>>>(s,aux);++w.ops.kernel_launches;
    int width=std::min(n,(1<<26)/m),limit=std::min({m,width,3072});
    w.dense();
    DenseStep factor(w,limit);
    auto V=w.vec(size_t(m)*width),rhs=w.vec(limit);
    CG cg(w,m);
    double one=1.,zero=0.,minus=-1.;
    auto solve=[&](int k,double sigma,double eps){
        if(!k)return;
        if(std::min(m,k)>limit){
            cuda_ok(cudaMemsetAsync(cg.dots,0,5*sizeof(double)));
            residual<<<M,256>>>(s,cg,true);update<<<1,1>>>(cg,true,eps);
            w.ops.kernel_launches+=2;
            for(int i=0;i<128&&w.live();++i){
                corr(cg.p,s.ad);
                product<<<m,256>>>(p.A,s,cg,sigma);
                residual<<<M,256>>>(s,cg,false);update<<<1,1>>>(cg,false,eps);
                w.ops.kernel_launches+=3;++w.ops.a_calls;
                if(read_control(cg.stop))break;
                direction<<<M,256>>>(cg,m);++w.ops.kernel_launches;
            }
            ++w.ops.solves;return;
        }
        int r=std::min(m,k);bool small=k<m;
        for(int off=0;off<k;off+=width){
            int h=std::min(width,k-off);
            cuda_ok(cudaMemsetAsync(V,0,size_t(h)*m*sizeof(double)));
            gather<<<h,256>>>(p.AT,s,V,off);++w.ops.kernel_launches;
            ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,small?CUBLAS_OP_T:CUBLAS_OP_N,
                          r,small?m:h,&one,V,m,off?&one:&zero,factor.L,r));
        }
        double shift=1./sigma;
        ridge<<<blocks(r),256>>>(factor.L,r,shift);++w.ops.kernel_launches;
        factor.chol(r,factor.L);
        if(small){
            ok(cublasDgemv(w.h,CUBLAS_OP_T,m,k,&one,V,m,s.d,1,&zero,rhs,1));
            factor.apply(k,factor.L,rhs);
            ok(cublasDgemv(w.h,CUBLAS_OP_N,m,k,&minus,V,m,rhs,1,&one,s.d,1));
        }else{
            ok(cublasDscal(w.h,m,&shift,s.d,1));factor.apply(m,factor.L,s.d);
        }
        w.check();
    };
    // Dual proximal Newton. The generalized Hessian is I + sigma V_J V_J'.
    double sigma=1.;
    for(int t=0;t<24&&w.live();++t){
        double eps=fmax(.002*tol,.01/(sigma*sqrt(sigma)));
        for(int i=0;i<40&&w.live();++i){
            ihpr_time::Span iteration_time(ihpr_time::Newton);
            cuda_ok(cudaMemsetAsync(code,0,sizeof(int)));
            cuda_ok(cudaMemsetAsync(aux,0,32*sizeof(double)));
            corr(s.u,s.a);
            proximal<<<G,256>>>(s,sigma,code);
            gradient<<<m,256>>>(p.A,s,aux);
            int k=read_control(code);
            merit::converged<<<1,1>>>(aux,eps,code);
            w.ops.kernel_launches+=3;++w.ops.a_calls;
            ++w.ops.steps;++w.ops.trials;++w.ops.corrections;
            if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
            if(w.trace)fprintf(stderr,"l1 outer %d newton %d active %d\n",t,i,k);
            if(read_control(code)||i==39){
                recover<<<G,256>>>(p,s,out);++w.ops.kernel_launches;
                if(accept())return true;
                std::swap(s.x,s.v);break;
            }
            solve(k,sigma,fmin(1e-2,eps));
            corr(s.d,s.ad);
            cuda_ok(cudaMemsetAsync(aux,0,32*sizeof(double)));
            objective<<<M,256>>>(s,aux);
            search<<<dim3(G,30),256>>>(s,sigma,aux);
            merit::select_step<<<1,1>>>(aux,30,code);
            w.ops.kernel_launches+=3;
            int a=read_control(code);if(a<0)return false;
            advance<<<M,256>>>(s,a);++w.ops.kernel_launches;
        }
        sigma=fmin(1.e8,4.*sigma);
    }
    return false;
}
}
