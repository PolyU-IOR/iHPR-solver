#pragma once
// Weighted affine elimination followed by HPR on the graph of leaf variables.
namespace gd::reduced::agg {
struct Lift {
    int n,k,*row,*ptr,*end,*order,*col;
    double *v,*offset,*diag,*pivot,*rhs;
};
__global__ void choose(Model p,int *owner,int *bad){
    int i=int(idx());
    if(i<int(p.Q.ncol)&&(degree(p.Q,i)!=1||p.Q.col_ind[p.Q.row_ptr[i]]!=size_t(i)||
       !(diag(p,i)>0.)))reject(bad);
    if(i>=int(p.A.nrow))return;
    if(p.AL[i]!=p.AU[i]||!isfinite(p.AL[i])){reject(bad);return;}
    int l=0,r=0,a=-1,b=-1;
    for(size_t t=p.A.row_ptr[i];t<p.A.row_ptr[i+1];++t){
        if(p.A.values[t]<0){l++;a=int(p.A.col_ind[t]);}
        if(p.A.values[t]>0){r++;b=int(p.A.col_ind[t]);}
    }
    int j=l==1?a:r==1?b:-1;
    if(j>=0)atomicMax(owner+j,i);
}
// Only structural indices are inspected on the host. A path count
// bounds allocation before cancellation and combining repeated leaves.
inline bool topology(Work& w,Model p,Lift& g,std::vector<int>& level){
    int n=int(p.Q.ncol),m=int(p.A.nrow);
    auto pick=w.mem.alloc<int>(n);
    cuda_ok(cudaMemsetAsync(pick,255,n*sizeof(int)));
    choose<<<blocks(std::max(n,m)),256>>>(p,pick,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad))return false;
    auto row=flow::host(pick,n);
    int k=int(std::count(row.begin(),row.end(),-1));
    if(k<1||k>8192||4*k>3*n)return false;
    auto r=flow::host(p.A.row_ptr,m+1),c=flow::host(p.A.col_ind,p.A.nnz);
    std::vector<int> order,used(m),width(n,-1);
    for(int i=0;i<n;++i){
        if(row[i]<0){order.push_back(i);width[i]=1;}
        else used[row[i]]=1;
    }
    level={0,k};
    auto count=[&](int i){
        int total=0,j=row[i];
        for(size_t t=r[j];t<r[j+1];++t)if(int(c[t])!=i){
            if(width[c[t]]<0)return -1;
            total+=width[c[t]];
            if(total>8192)return INT_MAX;
        }
        return total;
    };
    while(int(order.size())<n){
        for(int i=0;i<n;i++)if(width[i]<0){
            int s=count(i);
            if(s==INT_MAX)return false;
            if(s>=0)order.push_back(i);
        }
        if(int(order.size())==level.back()||level.size()>64)return false;
        for(int i=level.back();i<int(order.size());++i)width[order[i]]=count(order[i]);
        level.push_back(int(order.size()));
    }
    for(int i=0;i<m;i++)if(!used[i]){
        int j=int(row.size());row.push_back(i);order.push_back(j);
        int s=count(j);if(s<0||s==INT_MAX)return false;
        width.push_back(s);
    }
    if(int(order.size())>n)level.push_back(int(order.size()));
    std::vector<int> ptr{0};
    size_t pairs=0;
    for(int a:width){
        pairs+=size_t(a)*a;
        if(pairs>(1u<<27)||ptr.back()>1<<24)return false;
        ptr.push_back(ptr.back()+a);
    }
    int h=int(row.size());
    auto data=[&](const auto& a){return w.mem.upload(a.data(),a.size());};
    g={n,k,data(row),data(ptr),w.mem.alloc<int>(h),data(order),w.mem.alloc<int>(ptr.back()),
       w.vec(ptr.back()),w.vec(h),w.vec(h),w.vec(n),w.vec(k)};
    return true;
}
__global__ void expand(Model p,Lift g,Box b,Iter d,int first,int last){
    int t=int(idx())+first;if(t>=last)return;
    int i=g.order[t],j=g.row[i],end=g.ptr[i];
    double offset=0.;
    if(j<0){
        g.col[end]=t;g.v[end++]=1.;
    }else{
        double u=i<g.n?entry(p.A,j,i):-1.;
        if(i<g.n)g.pivot[i]=u;
        offset=p.AL[j]/u;
        for(size_t e=p.A.row_ptr[j];e<p.A.row_ptr[j+1];++e){
            int z=int(p.A.col_ind[e]);if(z==i)continue;
            double v=-p.A.values[e]/u;
            offset=fma(v,g.offset[z],offset);
            for(int a=g.ptr[z];a<g.end[z];a++){
                int pos=g.ptr[i];
                while(pos<end&&g.col[pos]!=g.col[a])++pos;
                if(pos==end){g.col[pos]=g.col[a];g.v[end++]=0.;}
                g.v[pos]=fma(v,g.v[a],g.v[pos]);
            }
        }
    }
    g.end[i]=end;g.offset[i]=offset;
    bool x=i<g.n;
    b.lo[i]=x?p.l[i]:0.;b.hi[i]=x?p.u[i]:0.;
    b.g[i]=x?p.c[i]:0.;g.diag[i]=x?diag(p,i):0.;
    b.x[i]=project(0.,b.lo[i],b.hi[i]);
    double scale=0.;
    if(!x)for(int e=g.ptr[i];e<end;++e){
        double v=g.v[e];scale+=v*v/g.diag[g.order[g.col[e]]];
    }
    d.base[i]=x?g.diag[i]:(scale>0.?1./scale:1.);
}
__global__ void gram(Lift g,Box b,Iter d,double *L){
    int i=int(idx())/32,l=threadIdx.x&31;if(i>=b.n)return;
    double h=i<g.n?d.d[i]:16384.*d.base[i];
    if(!l&&i>=g.n)d.d[i]=h;
    h+=g.diag[i];
    for(int t=g.ptr[i]+l;t<g.end[i];t+=32){
        int j=g.col[t];
        double w=h*g.v[t];
        for(int u=g.ptr[i];u<g.end[i];u++){
            int k=g.col[u];if(k<=j)atomicAdd(L+k*g.k+j,w*g.v[u]);
        }
    }
}
__global__ void rhs(Lift g,Box b,Iter d){
    int i=int(idx());if(i>=b.n)return;
    double z=b.z[i]-fma(g.diag[i],g.offset[i],b.g[i])+d.d[i]*(b.x[i]-g.offset[i]);
    for(int e=g.ptr[i];e<g.end[i];e++)atomicAdd(g.rhs+g.col[e],z*g.v[e]);
}
__global__ void apply(Lift g,Box b,Iter d){
    int i=int(idx());if(i>=b.n)return;
    double v=g.offset[i]-b.x[i];
    for(int t=g.ptr[i];t<g.end[i];++t)v=fma(g.v[t],g.rhs[g.col[t]],v);
    d.r[i]=v;
}
__global__ void recover(Model p,Lift g,Box b,Point out,int first,int last){
    int t=int(idx())+first;if(t>=last)return;
    int i=g.order[t],j=g.row[i];
    if(i>=g.n){out.y[j]=b.z[i];return;}
    out.x[i]=b.x[i];out.z[i]=b.z[i];
    if(j>=0){
        double r=fma(g.diag[i],b.x[i],b.g[i])-b.z[i];
        out.y[j]=(r-dot(p.AT,i,out.y))/g.pivot[i];
    }
}
inline bool optimize(Work &w,Model p,Point out,std::function<bool()> &accept){
    Lift g{};std::vector<int> level;
    if(!topology(w,p,g,level))return false;
    int h=level.back(),G=blocks(h),k=g.k;
    if(w.trace)fprintf(stderr,"Condensed equality graph %d leaf coordinates, %d extra rows\n",k,h-g.n);
    Box b(w,h,false);Iter d(w,h);
    for(size_t t=1;t<level.size();++t)
        expand<<<blocks(level[t]-level[t-1]),256>>>(p,g,b,d,level[t-1],level[t]);
    w.ops.kernel_launches+=level.size()-1;
    w.dense();
    DenseStep op(w,k);
    double scale=.25;
    for(int epoch=0;epoch<32&&w.live();++epoch){
        metric<<<G,256>>>(b,d,scale);
        cuda_ok(cudaMemsetAsync(op.L,0,size_t(k)*k*sizeof(double)));
        gram<<<blocks(h,8),256>>>(g,b,d,op.L);
        w.ops.kernel_launches+=2;
        op.chol(k,op.L);
        for(int i=0;i<2&&w.live();i++){
            cuda_ok(cudaMemsetAsync(g.rhs,0,k*sizeof(double)));
            rhs<<<G,256>>>(g,b,d);
            op.apply(k,op.L,g.rhs);
            apply<<<G,256>>>(g,b,d);
            halpern<<<G,256>>>(b,d,i?.25:2./3.);
            w.ops.kernel_launches+=3;w.hpr_step();
        }
        cuda_ok(cudaMemsetAsync(out.y,0,p.A.nrow*sizeof(double)));
        for(int t=int(level.size())-1;t>0;--t)
            recover<<<blocks(level[t]-level[t-1]),256>>>(p,g,b,out,level[t-1],level[t]);
        w.ops.kernel_launches+=level.size()-1;
        if(accept())return true;
        scale=std::max(1e-6,scale*.5);
    }
    return false;
}
}
