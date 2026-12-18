// Independent tiny dense reference and adjoint tests run inside CUDA.
// The C++ driver reads files, manages handles, and checks API status only.
#include "../../include/ihpr/solver.h"
#include "../../src/qp/hpr/maps.cuh"
#include <cmath>
#include <cstdio>
#include <memory>
#include <cstdlib>

namespace {
using namespace gd;
constexpr int MAX=4;
struct Test{int bad;double error;};
struct V {double x[MAX];};
struct Matrix {
    int m,n;
    double a[MAX][MAX];
    __device__ void read(Mat mat){
        m=int(mat.nrow);n=int(mat.ncol);
        for(int i=0;i<m;i++)for(size_t t=mat.row_ptr[i];t<mat.row_ptr[i+1];++t)
            a[i][mat.col_ind[t]]=mat.values[t];
    }
    __device__ V act(V v,bool transpose=false)const{
        V y{};
        for(int i=0;i<m;++i)for(int j=0;j<n;++j){
            if(transpose)y.x[j]+=a[i][j]*v.x[i];
            else y.x[i]+=a[i][j]*v.x[j];
        }
        return y;
    }
    __device__ double norm(bool transpose=false)const{
        double norm=0.;
        for(int i=0;i<(transpose?n:m);++i){
            double s=0.;
            for(int j=0;j<(transpose?m:n);++j)s+=fabs(transpose?a[j][i]:a[i][j]);
            norm=fmax(norm,s);
        }
        return norm;
    }
};
__device__ double clip(double x,double l,double u){return fmax(l,fmin(x,u));}
__device__ void projection(Model p,V &v){
    const int m=int(p.A.nrow),linear=m-int(p.qc.cone_dim);
    for(int i=0;i<linear;i++)v.x[i]=clip(v.x[i],p.AL[i],p.AU[i]);
    if(m>linear){
        double t=v.x[linear]-p.soc_rhs[linear],h=0.;
        for(int i=linear+1;i<m;i++)h=hypot(h,v.x[i]-p.soc_rhs[i]);
        if(h<=t)return;
        if(h<=-t){
            for(int i=linear;i<m;i++)v.x[i]=p.soc_rhs[i];
        }else{
            v.x[linear]=p.soc_rhs[linear]+.5*(h+t);
            for(int i=linear+1;i<m;i++)v.x[i]=p.soc_rhs[i]+.5*(1+t/h)*(v.x[i]-p.soc_rhs[i]);
        }
    }
}
__device__ void close(Test &t,double x,double y){
    double e=fabs(x-y)/(1.+fabs(y));
    if(!isfinite(e)||e>5.e-11){
        printf("map mismatch observed=%.17g reference=%.17g\n",x,y);
        t.bad=1;
    }
    t.error=fmax(t.error,e);
}
// Independent recurrence: store p=Qw itself. No representative of w,
// null component or shadow-update kernel is used in this reference.
struct Full {V x,p,z,y,s;};
__device__ void avg(V &v,V bar,V initial,double a){
    for(int j=0;j<MAX;j++)v.x[j]=a*initial.x[j]+(1-a)*(2*bar.x[j]-v.x[j]);
}
__device__ double inflate(double t){return t>0.?1.05*t:1.;}
__global__ void study(Model p,CCMethod id,Point out,double consistency,double equality,Test *result){
    Matrix q{},a{};q.read(p.Q);a.read(p.A);
    const int n=q.n,m=a.m;
    const bool scaled=id==CC_MAP_D1_SCALED,block=id==CC_MAP_D1_BLOCK||scaled;
    const bool d1=id==CC_MAP_D1||id==CC_MAP_D1_SGS||block;
    const bool primal=id==CC_MAP_P1,sgs=id==CC_MAP_D2_SGS||id==CC_MAP_D1_SGS||block;
    const double L=a.norm()*a.norm(true),M=q.norm(),sigma=.75;
    double beta[MAX],coupled=0.,d[MAX],alpha[MAX],schur[MAX];
    for(int j=0;j<n;j++){
        double off=0.,col=0.;
        for(int k=0;k<n;k++)if(j!=k)off+=fabs(q.a[j][k]);
        for(int i=0;i<m;i++)col+=fabs(a.a[i][j]);
        double mass=fmax(off+q.a[j][j],col);
        d[j]=scaled&&mass>0?sigma/mass:sigma;
        // Eliminate the scalar w block in the dense reference.
        double t=d[j]*q.a[j][j];
        schur[j]=off==0.?d[j]-d[j]*t/(1.+t):d[j];
        beta[j]=off==0.?d[j]*q.a[j][j]:-1.;
        if(off>0.)coupled=fmax(coupled,d[j]*(off+q.a[j][j]));
    }
    for(int j=0;j<n;j++){
        double bound=block?(beta[j]<0?coupled:beta[j]):sigma*M;
        beta[j]=1+(sgs?1:2)*bound;
    }
    for(int i=0;i<m;i++){
        double bound=0.;
        for(int k=0;k<m;k++)for(int j=0;j<n;j++)
            bound+=fabs(a.a[i][j]*a.a[k][j])*schur[j];
        alpha[i]=scaled?bound:(d1&&!sgs?2:1)*sigma*L;
    }
    int start=m-int(p.qc.cone_dim);
    if(scaled&&start<m){
        double peak=0.;
        for(int i=start;i<m;i++)peak=fmax(peak,alpha[i]);
        for(int i=start;i<m;i++)alpha[i]=peak;
    }
    for(int i=0;i<m;i++)alpha[i]=inflate(alpha[i]);
    const double gamma=(sgs?1.05:2.1)*sigma;
    const double rho=inflate(M+sigma*L),eta=.05*sigma;
    Full u{},bar{};
    V zout{},yout{};
    for(int segment=0;segment<2;segment++){
        Full initial=u;
        int length=segment?5:7;
        for(int step=0;step<length;step++){
            if(primal){
                auto ax=a.act(u.x),qx=q.act(u.x);
                for(int i=0;i<m;i++)ax.x[i]=sigma*(ax.x[i]-u.s.x[i])-u.y.x[i];
                auto at=a.act(ax,true);
                for(int j=0;j<n;j++){
                    double raw=u.x.x[j]-(qx.x[j]+p.c[j]+at.x[j])/rho;
                    bar.x.x[j]=clip(raw,p.l[j],p.u[j]);
                    zout.x[j]=(bar.x.x[j]-raw)*rho;
                }
                ax=a.act(bar.x);
                V arg{};
                for(int i=0;i<m;i++){
                    bar.y.x[i]=u.y.x[i]-sigma*(ax.x[i]-u.s.x[i]);
                    arg.x[i]=(sigma*ax.x[i]-bar.y.x[i]+eta*u.s.x[i])/(sigma+eta);
                }
                bar.s=arg;projection(p,bar.s);
                for(int i=0;i<m;i++)yout.x[i]=(sigma+eta)*(bar.s.x[i]-arg.x[i]);
            }else{
                auto aty=a.act(u.y,true),qw=u.p;
                V tmp{},v{};
                for(int j=0;j<n;j++){
                    double raw=u.x.x[j]+d[j]*(aty.x[j]-qw.x[j]-p.c[j]);
                    if(d1){
                        bar.x.x[j]=clip(raw,p.l[j],p.u[j]);
                        bar.z.x[j]=(bar.x.x[j]-raw)/d[j];
                        tmp.x[j]=2*bar.x.x[j]-u.x.x[j];
                    }else tmp.x[j]=raw+sigma*u.z.x[j];
                }
                if(d1&&sgs){
                    auto qv=q.act(tmp);
                    for(int j=0;j<n;j++)tmp.x[j]-=d[j]*(qv.x[j]-qw.x[j])/beta[j];
                }
                auto av=a.act(tmp);
                for(int i=0;i<m;i++)av.x[i]-=alpha[i]*u.y.x[i];
                V vproj=av;projection(p,vproj);
                for(int i=0;i<m;i++)bar.y.x[i]=(vproj.x[i]-av.x[i])/alpha[i];
                if(!d1){
                    aty=a.act(bar.y,true);
                    for(int j=0;j<n;j++)bar.x.x[j]=u.x.x[j]+sigma*(aty.x[j]-qw.x[j]+u.z.x[j]-p.c[j]);
                }
                for(int j=0;j<n;j++){
                    v.x[j]=2*bar.x.x[j]-u.x.x[j];
                    tmp.x[j]=v.x[j];
                }
                auto qv=q.act(tmp);
                for(int j=0;j<n;j++)bar.p.x[j]=qw.x[j]+(qv.x[j]-qw.x[j])/beta[j];
                if(!d1){
                    for(int j=0;j<n;j++){
                        double raw=v.x[j]-gamma*u.z.x[j]-(sgs?sigma*(bar.p.x[j]-qw.x[j]):0.);
                        bar.z.x[j]=(clip(raw,p.l[j],p.u[j])-raw)/gamma;
                        tmp.x[j]=bar.z.x[j]-u.z.x[j];
                    }
                }else if(sgs){
                    V dy{};
                    for(int i=0;i<m;i++)dy.x[i]=bar.y.x[i]-u.y.x[i];
                    tmp=a.act(dy,true);
                }
                if(sgs){
                    for(int j=0;j<n;j++)tmp.x[j]*=d[j];
                    auto qd=q.act(tmp);
                    for(int j=0;j<n;j++)bar.p.x[j]+=qd.x[j]/beta[j];
                }
                zout=bar.z;yout=bar.y;
            }
            if(step+1==length)u=bar;
            else{
                double t=1./(step+2.);
                avg(u.x,bar.x,initial.x,t);avg(u.y,bar.y,initial.y,t);
                avg(u.z,bar.z,initial.z,t);avg(u.p,bar.p,initial.p,t);avg(u.s,bar.s,initial.s,t);
            }
        }
    }
    auto &r=*result;
    for(int j=0;j<n;j++){close(r,out.x[j],bar.x.x[j]);close(r,out.z[j],zout.x[j]);}
    for(int i=0;i<m;i++)close(r,out.y[i],yout.x[i]);
    if(!primal){
        double ec=0.,ee=0.;
        for(int j=0;j<n;j++){
            double qx=0.,aty=0.;
            for(int k=0;k<n;k++)qx+=q.a[j][k]*bar.x.x[k];
            for(int k=0;k<m;k++)aty+=a.a[k][j]*bar.y.x[k];
            ec=fmax(ec,fabs(bar.p.x[j]-qx));
            ee=fmax(ee,fabs(aty-bar.p.x[j]+bar.z.x[j]-p.c[j]));
        }
        close(r,consistency,ec);close(r,equality,ee);
    }
}
struct Oracle {double *x,*y,*q,*ax,*at,*clip,*proj,*value;};
__global__ void data(Model p,Oracle o){
    for(size_t j=0;j<p.Q.ncol;j++)o.x[j]=.375-1.25*j;
    for(size_t i=0;i<p.A.nrow;i++)o.y[i]=-.25-.625*i;
}
__global__ void adjoint(Model p,Oracle o,Test *out){
    auto &t=*out;
    Matrix q{},a{};q.read(p.Q);a.read(p.A);
    V x{},y{};double v=0.,w=0.;
    for(int j=0;j<q.n;j++)x.x[j]=o.x[j];
    for(int i=0;i<a.m;i++)y.x[i]=o.y[i];
    auto qx=q.act(x),ax=a.act(x);
    auto at=a.act(y,true);
    projection(p,y);
    for(int j=0;j<q.n;j++){
        close(t,o.q[j],qx.x[j]);close(t,o.at[j],at.x[j]);
        close(t,o.clip[j],clip(o.x[j],p.l[j],p.u[j]));
        v+=o.at[j]*o.x[j];
    }
    for(int i=0;i<a.m;i++){
        close(t,o.ax[i],ax.x[i]);close(t,o.proj[i],y.x[i]);
        w+=o.ax[i]*o.y[i];
    }
    close(t,v,w);close(t,*o.value,0.);
}
void ok(HPRQPStatus code){require(code==HPRQP_STATUS_OK,"oracle failed");}
}
int main(int argc,char **argv)try{
    if(argc!=3)return 2;
    int mode=std::atoi(argv[1]);
    // Use mode 8 for the unprofiled, fused scaled D1 implementation.
    bool fused=mode==8;
    if(fused)mode=CC_MAP_D1_SCALED;
    if(mode<0||mode>CC_MAP_D1_SCALED)return 2;
    CCGPU *g=nullptr;
    ok(cc_gpu_open(argv[2],&g));
    std::unique_ptr<CCGPU,decltype(&cc_gpu_close)> guard(g,cc_gpu_close);
    const auto &p=gd::maps::view(g);
    size_t n=0,m=0;
    ok(cc_gpu_shape(g,&n,&m));
    require(n && n<=MAX && m<=MAX && p.num_row_cones<=1,"fixture dimensions");
    Pool mem;Test *device=mem.alloc<Test>(1,true);
    if(!mode){
        require(cc_gpu_require(g,CC_ORACLE_SHIFTED_SOLVE|CC_ORACLE_DERIVATIVES)==
                HPRQP_STATUS_NOT_IMPLEMENTED,"unsupported capability");
        ok(cc_gpu_require(g,CC_ORACLE_BOX_VALUE|CC_ORACLE_DIAGONAL_PROX|CC_ORACLE_TRANSLATED_CONES));
        auto vec=[&](size_t k){return mem.alloc<double>(k);};
        Oracle o{vec(n),vec(m),vec(n),vec(m),vec(n),vec(n),vec(m),vec(1)};
        data<<<1,1>>>(p,o);
        ok(cc_gpu_apply_Q(g,o.x,o.q));ok(cc_gpu_apply_A(g,o.x,o.ax));ok(cc_gpu_apply_AT(g,o.y,o.at));
        ok(cc_gpu_prox_phi(g,o.x,.5,o.clip));ok(cc_gpu_project_K(g,o.y,o.proj));
        ok(cc_gpu_phi_value(g,o.clip,o.value));
        ok(cc_gpu_sync(g));adjoint<<<1,1>>>(p,o,device);
    }else{
        CCDeviceStats stats{};CCOperationProfile events{};
        CCMethod id=CCMethod(mode);
        Point point=gd::point(mem,p);
        gd::maps::Engine engine(p,id,.75,stats,events,!fused);
        require(engine.segment(point,7)&&engine.segment(point,5),"invalid HPR segment");
        double residual[2]{};
        if(id!=CC_MAP_P1)engine.dual_diagnostics(point,residual);
        size_t products=12*size_t(p.Q.nnz!=0);
        if(p.Q.nnz&&(id==CC_MAP_D2_SGS||((id==CC_MAP_D1_SGS||id==CC_MAP_D1_BLOCK||id==CC_MAP_D1_SCALED)&&m)))
            products*=2;
        require(stats.q_calls==products||(fused&&products==24&&stats.q_calls==12),
                "unexpected Q product count");
        study<<<1,1>>>(p,id,point,residual[0],residual[1],device);
    }
    cuda_ok(cudaGetLastError());
    Test t=read_control(device);
    std::printf("{\"mode\":\"maps\",\"method\":%d,\"bad\":%d,\"error\":%.17g}\n",mode,t.bad,t.error);
    return t.bad?1:0;
}catch(std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 2;}
