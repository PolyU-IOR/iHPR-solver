#pragma once
// Linear objective with one squared norm of an affine image. Condense only
// certified free residual columns and fixed variables. Keep the primal HPR
// point intact until the reduced Newton correction passes the original gate.
namespace gd::reduced::ball {
struct Count {int n,e,k;};
struct Map {
    int N,l,h,*id,*row,*owner;double *scale;
    Count *count;
    Map(Work &w,Model p):N(int(p.Q.ncol)),l(int(p.A.nrow-p.qc.cone_dim)),
        h(int(p.qc.diagonal.nnz)),id(w.mem.alloc<int>(N,true)),row(w.mem.alloc<int>(h)),
        owner(w.mem.alloc<int>(l,true)),scale(w.vec(1,true)),count(w.mem.alloc<Count>(1,true)){}
};
__global__ void links(Model p,Map m,int *bad){
    int i=int(idx());if(i>=m.h)return;
    int j=int(p.qc.diagonal.col_ind[i]);
    if(degree(p.AT,j)!=2||p.c[j]!=0.||p.l[j]!=-INFINITY||p.u[j]!=INFINITY||
       !(p.qc.offset[0]<0.))return reject(bad);
    int r=m.row[i]=int(p.AT.col_ind[p.AT.row_ptr[j]]);
    if(r>=m.l||p.AL[r]!=p.AU[r]||!isfinite(p.AL[r])||
       atomicCAS(m.owner+r,0,j+1)!=0)return reject(bad);
    m.id[j]=-2;
}
__global__ void count(Model p,Map m){
    int j=int(idx());if(j>=m.N+m.l)return;
    int i=j-m.N;
    if(i>=0){
        if(m.owner[i])return;
        if(p.AL[i]==p.AU[i]){atomicAdd(&m.count->e,1);return;}
        atomicAdd(&m.count->k,int(isfinite(p.AL[i]))+int(isfinite(p.AU[i])));
    }else if(!m.id[j]){
        if(p.l[j]==p.u[j]){m.id[j]=-1;return;}
        merit::maximum(m.scale,p.c[j]);
        m.id[j]=atomicAdd(&m.count->n,1);
        atomicAdd(&m.count->k,int(isfinite(p.l[j]))+int(isfinite(p.u[j])));
    }
}
constexpr int width=8;
struct Face {
    int ref,n,col[width];double a[width],sign,b,g,s,y,ds,dy,offset;
    __device__ double apply(const double *x)const{
        double v=0.;for(int i=0;i<n;++i)v=fma(a[i],x[col[i]],v);
        return v;
    }
};
struct Eq {int row;double scale,b,y;};
struct Step {double ap,ad,center;};
struct System {
    int n,e,k;Face *f;Eq *eq;Step *step;
    double *H,*B,*E,*cost,*x,*grad,*dx,*dy;
    System(Work &w,Map m,Count c):n(c.n),e(c.e),k(c.k+1),f(w.mem.alloc<Face>(k,true)),
        eq(w.mem.alloc<Eq>(e)),step(w.mem.alloc<Step>(1)),H(w.vec(m.h*(n+1),true)),
        B(w.vec((n+1)*(n+1))),E(w.vec(e*n,true)),cost(w.vec(n)),x(w.vec(n+1)),
        grad(w.vec(n+1)),dx(w.vec(n)),dy(w.vec(e)){}
};
__global__ void image(Model p,Map m,System a,int *bad){
    int i=blockIdx.x,r=m.row[i],j=m.owner[r]-1;
    double d=entry(p.A,r,j),s=sqrt(p.qc.diagonal.values[i]/(-2.*p.qc.offset[0]))/d;
    if(!isfinite(s))return reject(bad);
    double b=0.;
    for(auto h=p.A.row_ptr[r]+threadIdx.x;h<p.A.row_ptr[r+1];h+=256){
        int k=int(p.A.col_ind[h]),t=m.id[k];double v=p.A.values[h];
        if(t>=0)a.H[t*m.h+i]=-s*v;
        else if(t==-1)b=fma(v,p.l[k],b);
        else if(k!=j)reject(bad);
    }
    b=flow::sum(b);
    if(!threadIdx.x)a.H[a.n*m.h+i]=s*(p.AL[r]-b);
}
__global__ void sides(Model p,Point warm,Map m,System a,int *bad){
    int j=int(idx()),r=j-m.N;
    if(j>=m.N+m.l)return;
    if(!j)a.x[a.n]=1.;
    bool row=r>=0;
    if(row?m.owner[r]!=0:m.id[j]<0)return;
    double lo=row?p.AL[r]:p.l[j],hi=row?p.AU[r]:p.u[j];
    double y=row?warm.y[r]:warm.z[j],unit=fmax(1.,*m.scale);
    if(!row){
        a.cost[m.id[j]]=p.c[j]/unit;a.x[m.id[j]]=warm.x[j];
    }
    if(!isfinite(lo)&&!isfinite(hi))return;
    bool eq=lo==hi;int index=eq?atomicAdd(&m.count->e,1):-1;
    Face b{};b.ref=j;double norm=0.,constant=0.;
    auto start=row?p.A.row_ptr[r]:0,end=row?p.A.row_ptr[r+1]:1;
    for(auto h=start;h<end;++h){
        int k=row?int(p.A.col_ind[h]):j,t=m.id[k];double v=row?p.A.values[h]:1.;
        if(t==-1){constant=fma(v,p.l[k],constant);continue;}
        if(t<0)return reject(bad);
        if(eq)a.E[index*a.n+t]=v;
        else{
            if(b.n>=width)return reject(bad);
            b.col[b.n]=t;b.a[b.n++]=v;
        }
        norm=fma(v,v,norm);
    }
    double u=rsqrt(norm);
    if(!(u>0.&&isfinite(u)))return reject(bad);
    if(eq){
        for(int i=0;i<a.n;++i)a.E[index*a.n+i]*=u;
        a.eq[index]={r,u,(lo-constant)*u,-y/(u*unit)};return;
    }
    for(int h=0;h<2;++h){
        double limit=h?hi:lo;if(!isfinite(limit))continue;
        auto &f=a.f[1+atomicAdd(&m.count->k,1)];f=b;
        f.sign=h?u:-u;f.b=(constant-limit)*f.sign;
        for(int i=0;i<f.n;++i)f.a[i]*=f.sign;
        f.y=fmax(.05,-y/(unit*f.sign));
    }
}
__global__ void quadratic(System a,bool init){
    double t=0.;
    for(int j=threadIdx.x;j<=a.n;j+=256)t=fma(a.grad[j],a.x[j],t);
    t=.5*(flow::sum(t)-1.);
    if(!threadIdx.x){
        auto &f=a.f[0];f.g=t;
        if(init){f.y=1.;f.s=fmax(.05,-t);}
    }
}
// In the affine prediction, factor L + J' (Y/S) J once. The second
// right-hand side uses the same differential and the centrality correction.
__global__ void hessian(System a,double *K){
    int k=int(idx());if(k>=a.n*a.n)return;
    int j=k/a.n,i=k%a.n;
    auto &f=a.f[0];
    K[k]=i<j?0.:f.y*(a.B[k+j]+a.grad[i]*a.grad[j]/f.s)+(i==j?1.e-11:0.);
}
__global__ void rows(System a,double *K,bool first,bool correct){
    int k=int(idx());if(k>=a.k)return;
    auto &f=a.f[k];
    if(k){
        f.g=f.apply(a.x)+f.b;
        if(first)f.s=fmax(.05,-f.g);
    }
    double d=f.y/f.s;
    f.offset=d*f.g+(correct?(a.step->center-f.ds*f.dy)/f.s:0.);
    if(!k)return;
    for(int i=0;i<f.n;++i){
        int r=f.col[i];
        atomicAdd(a.dx+r,-f.a[i]*(f.y+f.offset));
        if(!correct)for(int j=0;j<f.n;++j)atomicAdd(K+r+f.col[j]*a.n,d*f.a[i]*f.a[j]);
    }
}
__global__ void rhs(System a){
    int j=int(idx());if(j>=a.n)return;
    double v=fma(-a.grad[j],a.f[0].y+a.f[0].offset,-a.cost[j]);
    for(int h=0;h<a.e;++h)v=fma(-a.eq[h].y,a.E[h*a.n+j],v);
    a.dx[j]+=v;
}
__global__ void equalities(System a){
    int i=int(idx());if(i>=a.e)return;
    double v=-a.eq[i].b;
    for(int j=0;j<a.n;++j)v=fma(a.E[i*a.n+j],a.x[j]+a.dx[j],v);
    a.dy[i]=v;
}
__global__ void direction(System a){
    double v=0.;for(int j=threadIdx.x;j<a.n;j+=256)v=fma(a.grad[j],a.dx[j],v);
    v=flow::sum(v);
    for(int i=threadIdx.x;i<a.k;i+=256){
        auto &f=a.f[i];double t=i?f.apply(a.dx):v;
        f.ds=-(f.g+f.s+t);f.dy=f.offset+(f.y/f.s)*t;
    }
}
__global__ void fraction(System a,bool correct,int *bad){
    __shared__ double ap[256],ad[256];
    int k=threadIdx.x;double p=1.,d=1.,safety=correct?.99:1.;
    for(int i=k;i<a.k;i+=256){
        auto &f=a.f[i];
        if(!(isfinite(f.ds)&&isfinite(f.dy)&&f.s>0.&&f.y>0.))reject(bad);
        if(f.ds<0.)p=fmin(p,-safety*f.s/f.ds);
        if(f.dy<0.)d=fmin(d,-safety*f.y/f.dy);
    }
    ap[k]=p;ad[k]=d;
    __syncthreads();
    for(int h=128;h;h/=2){
        if(k<h){ap[k]=fmin(ap[k],ap[k+h]);ad[k]=fmin(ad[k],ad[k+h]);}
        __syncthreads();
    }
    double mu=0.,next=0.;
    if(!correct)for(int i=k;i<a.k;i+=256){
        auto &f=a.f[i];mu=fma(f.s,f.y,mu);
        next=fma(f.s+ap[0]*f.ds,f.y+ad[0]*f.dy,next);
    }
    mu=flow::sum(mu);next=flow::sum(next);
    if(!k){
        double t=correct?0.:project(next/mu,0.,1.);
        *a.step={ap[0],ad[0],t*t*t*mu/a.k};
    }
}
__global__ void update(System a){
    int i=int(idx());auto t=*a.step;
    if(i<a.n)a.x[i]=fma(t.ap,a.dx[i],a.x[i]);
    if(i<a.e)a.eq[i].y=fma(t.ad,a.dy[i],a.eq[i].y);
    if(i<a.k){
        auto &f=a.f[i];f.s=fma(t.ap,f.ds,f.s);f.y=fma(t.ad,f.dy,f.y);
    }
}
__global__ void recover(Model p,Map m,System a,Point out){
    int j=int(idx());if(j>=m.N)return;
    int k=m.id[j];out.z[j]=0.;
    out.x[j]=k>=0?project(a.x[k],p.l[j],p.u[j]):k==-1?p.l[j]:0.;
}
__global__ void prices(Map m,System a,Point out){
    int i=int(idx());double unit=fmax(1.,*m.scale);
    if(i<a.e){auto q=a.eq[i];out.y[q.row]=-unit*q.scale*q.y;}
    if(i>0&&i<a.k){
        auto &f=a.f[i];int j=f.ref;
        atomicAdd(j<m.N?out.z+j:out.y+(j-m.N),-unit*f.y*f.sign);
    }
}
__device__ double multiplier(Model p,Map m,System a){
    return fmax(1.,*m.scale)*a.f[0].y/(-2.*p.qc.offset[0]);
}
__global__ void restore(Model p,Map m,System a,Point out){
    int i=blockIdx.x,r=m.row[i],j=m.owner[r]-1;double t=0.;
    for(auto h=p.A.row_ptr[r]+threadIdx.x;h<p.A.row_ptr[r+1];h+=256)
        if(p.A.col_ind[h]!=size_t(j))t=fma(p.A.values[h],out.x[p.A.col_ind[h]],t);
    t=flow::sum(t);
    if(!threadIdx.x){
        double d=entry(p.A,r,j),x=out.x[j]=(p.AL[r]-t)/d;
        out.y[r]=multiplier(p,m,a)*p.qc.diagonal.values[i]*x/d;
    }
}
__global__ void normals(Model p,Map m,System a,Point out){
    int j=int(idx());
    if(!j)flow::price(p,out,0,multiplier(p,m,a));
    // Fixed coordinates do not occur in the diagonal quadratic row.
    if(j<m.N&&m.id[j]==-1)out.z[j]=p.c[j]-dot(p.AT,j,out.y);
}
bool fit(Work &w,Model p,Point warm,Point out,std::function<bool()> &accept){
    Map m(w,p);int G=blocks(m.N+m.l);
    links<<<blocks(m.h),256>>>(p,m,w.bad);
    count<<<G,256>>>(p,m);w.ops.kernel_launches+=2;
    Count c=read_control(m.count);
    if(read_control(w.bad)||c.n<1||c.n>6144||c.e>128||c.e>c.n||
       size_t(c.n+1)*m.h>(1u<<27))return false;
    cuda_ok(cudaMemsetAsync(m.count,0,sizeof(Count)));
    System a(w,m,c);int n=a.n,e=a.e,N=blocks(n),M=blocks(std::max(a.k,n));
    sides<<<G,256>>>(p,warm,m,a,w.bad);
    image<<<m.h,256>>>(p,m,a,w.bad);w.ops.kernel_launches+=2;
    if(read_control(w.bad))return false;
    w.dense();
    DenseStep op(w,n,e);
    double one=1.,zero=0.;
    ok(cublasDsyrk(w.h,CUBLAS_FILL_MODE_LOWER,CUBLAS_OP_T,n+1,m.h,&one,a.H,m.h,&zero,a.B,n+1));
    for(int k=0;k<48&&w.live();++k){
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        ok(cublasDsymv(w.h,CUBLAS_FILL_MODE_LOWER,n+1,&one,a.B,n+1,a.x,1,&zero,a.grad,1));
        quadratic<<<1,256>>>(a,!k);hessian<<<blocks(n*n),256>>>(a,op.L);
        w.ops.kernel_launches+=2;++w.ops.q_calls;
        for(int pass=0;pass<2;++pass){
            cuda_ok(cudaMemsetAsync(a.dx,0,n*sizeof(double)));
            rows<<<blocks(a.k),256>>>(a,op.L,!k&&!pass,pass);
            rhs<<<N,256>>>(a);w.ops.kernel_launches+=2;
            if(!pass){
                op.chol(n,op.L);
                if(e){
                    cuda_ok(cudaMemcpyAsync(op.Y,a.E,n*e*sizeof(double),cudaMemcpyDeviceToDevice));
                    op.apply(n,op.L,op.Y,e);
                    ok(cublasDgemm(w.h,CUBLAS_OP_T,CUBLAS_OP_N,e,e,n,&one,a.E,n,op.Y,n,&zero,op.S,e));
                    op.chol(e,op.S);
                }
            }
            op.apply(n,op.L,a.dx);
            if(e){
                equalities<<<blocks(e),256>>>(a);++w.ops.kernel_launches;
                op.apply(e,op.S,a.dy);op.mv(e,op.Y,a.dy,a.dx,false,-1.);
            }
            w.check();
            direction<<<1,256>>>(a);
            fraction<<<1,256>>>(a,pass,w.bad);
            w.ops.kernel_launches+=2;++w.ops.trials;
            if(read_control(w.bad))return false;
        }
        update<<<M,256>>>(a);
        recover<<<blocks(m.N),256>>>(p,m,a,out);
        cuda_ok(cudaMemsetAsync(out.y,0,m.l*sizeof(double)));
        prices<<<M,256>>>(m,a,out);
        restore<<<m.h,256>>>(p,m,a,out);
        normals<<<blocks(m.N),256>>>(p,m,a,out);
        w.ops.kernel_launches+=5;++w.ops.steps;++w.ops.corrections;
        if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
        if(accept())return true;
    }
    return false;
}
}
