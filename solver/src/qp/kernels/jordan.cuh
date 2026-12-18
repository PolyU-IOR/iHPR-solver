#pragma once
// Each normalized primal (1,z) has a dual (h,-p) in the same Lorentz cone.
// An independent dual vector allows both cone lengths to be enforced.
using Slice=conic::nt::Slice;
__global__ void assemble_pair(Model p,Resources a,KKT b,Support v,Slice d,bool first){
    int j=int(idx());if(j>=a.k)return;
    auto M=b.M;
    int r=a.box.n+j,t=M.row[r],end=M.row[r+1]-1,k=t-M.row[a.box.n];
    double norm=0.;
    for(int u=t;u<end;++u){
        int i=M.col[u],l=k+1+u-t;
        double w=v.price[i]=v.s[i]*adjoint(p,i,b.l,a.box.z+a.n,p.c[i]);
        if(first){
            d.u[l]=a.box.x[i]/v.s[i];
            d.v[l]=-w;
            norm=fma(w,w,norm);
        }
    }
    if(first){
        d.g[j]={k,1+end-t,conic::Lorentz};
        d.u[k]=1.;d.v[k]=sqrt(norm)+v.path->mu;
        d.du[k]=0.;
    }
}
// The spatial part of W^2 is a scalar diagonal plus one outer product.
// Represent that outer product by the existing radial row.
__global__ void arrow(Resources a,KKT b,Support v,Slice d,bool factor){
    int j=int(idx());if(j>=a.k)return;
    auto M=b.M;
    int r=a.box.n+j,k=d.g[j].start,start=M.row[r],end=M.row[r+1]-1;
    double s=d.d[k];
    for(int t=start;t<end;++t){
        int i=M.col[t],l=k+1+t-start;
        if(factor){M.val[t]=-d.f[l];M.val[M.row[i+1]-1]=-s;}
        b.r[i]=-v.price[i]-(d.v[l]+d.target[l]);
    }
    if(factor)M.val[end]=.5/s;
    b.r[r]=0.;
}
__global__ void components(Resources a,KKT b,Slice d){
    int j=int(idx());if(j>=a.k)return;
    int t=b.M.row[a.box.n+j];auto g=d.g[j];
    for(int l=1;l<g.size;++l)d.du[g.start+l]=b.step[b.M.col[t+l-1]];
}
__global__ void update_pair(Resources a,KKT b,Support v,Slice d){
    int i=int(idx());double t=d.step->primal,u=d.step->dual;
    if(i<a.n&&!v.s[i])a.box.x[i]=fma(t,b.step[i],a.box.x[i]);
    if(i>=a.n&&i<a.box.n)a.box.z[i]=fma(u,b.step[i],a.box.z[i]);
    if(i>=a.k)return;
    auto g=d.g[i];int r=b.M.row[a.box.n+i];
    for(int l=0;l<g.size;++l){
        int h=g.start+l;
        d.v[h]=fma(u,d.dv[h],d.v[h]);
        if(l){
            int k=b.M.col[r+l-1];
            d.u[h]=fma(t,d.du[h],d.u[h]);
            a.box.x[k]=d.u[h]*v.s[k];
        }
    }
    a.cone[i].lambda=d.v[g.start];
}
inline bool jordan(Work &w,Model p,System s,Resources a,KKT b,Support v,
                   double *scale,conic::Factor &solver,Point out,std::function<bool()> &accept){
    int G=blocks(std::max(a.k,a.box.n)),J=blocks(a.k);
    int *bad=w.mem.alloc<int>(1,true);
    auto saved=w.vec(b.M.n);
    auto detach=[&](double *x){
        auto y=w.vec(a.box.n);
        cuda_ok(cudaMemcpyAsync(y,x,a.box.n*sizeof(double),cudaMemcpyDeviceToDevice));return y;
    };
    a.box.x=detach(a.box.x);a.box.z=detach(a.box.z);
    conic::nt::Batch q(w.mem,a.k,a.k+int(p.qc.diagonal.nnz),bad);
    for(int i=0;i<24&&w.live();++i){
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        assemble_pair<<<J,256>>>(p,a,b,v,q.s,!i);
        affine_rows<<<G,256>>>(p,a,b,v);
        w.ops.kernel_launches+=2;
        cuda_ok(cudaMemcpyAsync(saved,b.r,b.M.n*sizeof(double),cudaMemcpyDeviceToDevice));
        for(int pass=0;pass<2;++pass){
            if(pass)cuda_ok(cudaMemcpyAsync(b.r,saved,b.M.n*sizeof(double),cudaMemcpyDeviceToDevice));
            q.right(bool(pass));
            arrow<<<J,256>>>(a,b,v,q.s,!pass);
            w.ops.kernel_launches+=2;
            if(read_control(bad))return false;
            linear_solve(w,b,a.n,scale,solver,bool(pass));
            components<<<J,256>>>(a,b,q.s);
            q.limit(bool(pass));
            w.ops.kernel_launches+=3;++w.ops.trials;
            if(read_control(bad))return false;
        }
        update_pair<<<G,256>>>(a,b,v,q.s);
        ++w.ops.kernel_launches;++w.ops.corrections;++w.ops.steps;
        if(auto c=ihpr_console::active)c->correction(w.ops.steps,w.ops.corrections);
        if(publish(w,p,s,a,out,accept))return true;
    }
    return false;
}
