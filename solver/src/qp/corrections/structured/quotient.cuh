#pragma once
// Included in gd::reduced::flow after the lower KKT graph is defined.
// Colors only propose a subspace. Check every solve in the full matrix.
namespace cells {
using Key=unsigned long long;
__device__ Key mix(Key v){
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
    v=(v^(v>>27))*0x94d049bb133111ebull;
    return v^(v>>31);
}
__device__ Key tag(double v){return mix(__double_as_longlong(v));}
__global__ void seed(Model p,KKT b,Key *color,int *bad){
    int i=int(idx()),n=int(p.Q.ncol),r=i-n;
    if(i>=b.M.n)return;
    if(i<n){
        if(b.M.row[i+1]!=b.M.row[i]+1)return reject(bad);
        int e=b.ref[b.M.row[i]].x;
        double q=e<0?0.:p.Q.values[e];
        // Ignore small differences in targets only when proposing cells.
        double c=q>0.?nearbyint(0x1p24*(p.c[i]/q)):p.c[i];
        color[i]=mix(tag(q)+3*tag(p.l[i])+5*tag(p.u[i])+7*tag(c==0.?0.:c)+1);
    }else if(r<b.l)color[i]=mix(tag(p.AL[r])+3*tag(p.AU[r])+2);
    else{
        int j=r-b.l;
        color[i]=mix(tag(p.qc.offset[j])+3);
        int t=int(p.row_cone_offsets[j])-b.l;
        b.role[t]=i;b.role[t+1]=-1;
        for(int h=t+2;h<int(p.row_cone_offsets[j+1])-b.l;++h)b.role[h]=i;
    }
}
// Refine both sides of the incidence graph. The two lifted copies
// of one linear incidence count once. Mark curvature separately.
__global__ void refine(Model p,KKT b,const Key *src,Key *dst){
    int i=int(idx()),n=int(p.Q.ncol);if(i>=b.M.n)return;
    Key s=0;
    if(i<n){
        for(auto t=p.AT.row_ptr[i];t<p.AT.row_ptr[i+1];++t){
            int r=int(p.AT.col_ind[t]),j=r<b.l?n+r:b.role[r-b.l];
            if(j>=0)s+=mix(src[j]^__double_as_longlong(p.AT.values[t]));
        }
    }else for(int t=b.M.row[i];t+1<b.M.row[i+1];++t){
        auto v=b.ref[t];Key f=src[b.M.col[t]];
        if(v.x>=0)s+=mix(f^__double_as_longlong(i<n+b.l?p.A.values[v.x]:p.qc.linear.values[v.x]));
        if(v.y>=0)s+=mix(f^__double_as_longlong(p.qc.diagonal.values[v.y])^1ull);
    }
    dst[i]=mix(3*src[i]+s);
}
__global__ void partition(int n,int l,int m,const Key *a,const Key *next,
                          int mask,int *slot,int *id,int2 *result){
    int i=int(idx());if(i>=m)return;
    int pos=int(a[i])&mask;
    for(;;pos=(pos+1)&mask){
        int j=atomicCAS(slot+pos,-1,i);
        if(j==-1){id[i]=i;atomicAdd(&result->x,1);return;}
        if(a[i]==a[j]&&(i<n)==(j<n)&&(i<n+l)==(j<n+l)){
            id[i]=j;
            if(next[i]!=next[j])atomicExch(&result->y,1);
            return;
        }
    }
}
struct Groups { int n,nz,*id,*entry;KKT q;double *error; };
bool build(Work &w,Model p,KKT b,const std::vector<int> &r,const std::vector<int> &c,
           conic::Factor &solver,Groups &g){
    int m=b.M.n,n=int(p.Q.ncol),G=blocks(m),size=1;
    while(size<2*m)size*=2;
    Pool temp;
    auto u=temp.alloc<Key>(m),v=temp.alloc<Key>(m);
    int *slot=temp.alloc<int>(size),*id=temp.alloc<int>(m);
    auto count=temp.alloc<int2>(1);
    seed<<<G,256>>>(p,b,u,w.bad);++w.ops.kernel_launches;
    if(read_control(w.bad)){cuda_ok(cudaMemsetAsync(w.bad,0,sizeof(int)));return false;}
    int k=0;
    for(int t=1;t<=512&&w.live();++t){
        refine<<<G,256>>>(p,b,u,v);++w.ops.kernel_launches;
        if(!(t&(t-1))){
            cuda_ok(cudaMemsetAsync(slot,255,size*sizeof(int)));
            cuda_ok(cudaMemsetAsync(count,0,sizeof(int2)));
            partition<<<G,256>>>(n,b.l,m,u,v,size-1,slot,id,count);
            ++w.ops.kernel_launches;
            auto h=read_control(count);
            if(4*h.x>3*m)return false;
            if(!h.y){k=h.x;break;}
        }
        std::swap(u,v);
    }
    if(!k)return false;
    auto ref=host(id,m);
    std::vector<int> index(m,-1);
    int z=0;
    for(int i=0;i<m;++i){
        if(i==n)g.n=z;
        if(index[ref[i]]<0)index[ref[i]]=z++;
        ref[i]=index[ref[i]];
    }
    require(z==k,"partition mismatch");
    std::vector<std::vector<int>> list(k);
    std::vector<int> row{0},col,to(c.size());
    for(int i=0;i<m;++i)for(int t=r[i];t<r[i+1];++t)list[ref[i]].push_back(t);
    for(auto &a:list){
        std::sort(a.begin(),a.end(),[&](int i,int j){return ref[c[i]]<ref[c[j]];});
        int last=-1;
        for(int t:a){
            int j=ref[c[t]];
            if(last!=j)col.push_back(last=j);
            to[t]=int(col.size())-1;
        }
        row.push_back(int(col.size()));
    }
    if(w.trace)fprintf(stderr,"KKT quotient %d -> %d, entries %zu -> %zu\n",m,k,c.size(),col.size());
    g.id=w.mem.upload(ref.data(),m);g.entry=w.mem.upload(to.data(),to.size());
    g.nz=int(col.size());g.error=w.vec(m);g.q.r=w.vec(k);g.q.step=w.vec(k);
    g.q.M={k,w.mem.upload(row.data(),row.size()),w.mem.upload(col.data(),col.size()),w.vec(col.size())};
    w.ops.device_bytes=std::max(w.ops.device_bytes,w.mem.bytes+temp.bytes);
    solver.setup(g.n,row,col,g.q.M,g.q.step,g.q.r,w.mem,true);
    return true;
}
// S has one unit per original row. Form S' M S and S' r without
// changing the original iterates, box bounds or penalty parameters.
__global__ void assemble(KKT b,Groups g,bool matrix){
    int i=int(idx());if(i>=b.M.n)return;
    atomicAdd(g.q.r+g.id[i],b.r[i]);
    if(matrix)for(int t=b.M.row[i];t<b.M.row[i+1];++t)
        atomicAdd(g.q.M.val+g.entry[t],b.M.val[t]);
}
__global__ void lift(KKT b,Groups g){
    int i=int(idx());if(i>=b.M.n)return;
    double x=b.step[i]=g.q.step[g.id[i]],s=-b.r[i];
    for(int t=b.M.row[i];t<b.M.row[i+1];++t){
        int j=b.M.col[t];double v=b.M.val[t];
        s=fma(v,g.q.step[g.id[j]],s);
        if(i!=j)atomicAdd(g.error+j,x*v);
    }
    atomicAdd(g.error+i,s);
}
__global__ void check(KKT b,Groups g,int *bad){
    int i=int(idx());if(i>=b.M.n)return;
    if(!(fabs(g.error[i])<=1.e-7*(1.+fabs(b.r[i]))&&isfinite(b.step[i])))reject(bad);
}
}
