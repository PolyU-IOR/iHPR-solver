#pragma once
#include "sparse.cuh"
#include "eliminate.cuh"

namespace conic::qp {
// One Y row per finite interval and per diagonal quadratic inequality.
// No scalar coefficient is examined on the host. A pair of interval sides
// shares the same input row, as do the two heads of each epigraph.
struct Layout {
    const Graph& graph;
    const std::vector<int2>& map;
};
struct Pattern {
    std::vector<int> ptr{0},col;
    std::vector<int2> source,link;
    Pattern(const Data &a,const Layout& layout){
        const auto& g=layout.graph;
        struct Slot{int j,head,tail;};
        std::vector<Slot> row;
        auto finish=[&](int diag){
            auto lt=[](Slot u,Slot v){return u.j<v.j;};
            if(!std::is_sorted(row.begin(),row.end(),lt))std::sort(row.begin(),row.end(),lt);
            for(auto t:row){
                if(int(col.size())>ptr.back()&&t.j==col.back()){
                    int2& s=source.back();
                    need((s.x<0&&t.head>=0)||(s.y<0&&t.tail>=0),"duplicate QP term");
                    if(t.head>=0)s.x=t.head;
                    if(t.tail>=0)s.y=t.tail;
                }else{col.push_back(t.j);source.push_back(make_int2(t.head,t.tail));}
            }
            col.push_back(int(ptr.size())-1);source.push_back(make_int2(diag,-1));
            ptr.push_back(int(col.size()));row.clear();
        };
        for(int i=0;i<a.n;i++){
            int diag=-1;
            for(int t=g.ptr[i];t<g.ptr[i+1];t++){
                int j=g.col[t];
                if(i==j)diag=t;
                if(j<i)row.push_back({j,t,-1});
            }
            finish(diag);
        }
        for(int2 r:layout.map){
            if(r.x<0){r.x=r.y;r.y=-1;}
            if(r.x<0)continue;
            auto b=a.groups[g.group[r.x]];
            if(r.x!=b.start)continue;
            link.push_back(r);
            for(int t=g.ptr[r.x];t<g.ptr[r.x+1];t++)row.push_back({g.col[t],t,-1});
            if(b.kind==Lorentz){
                need(b.size>=3&&r.y<0,"invalid quadratic row");
                for(int j=r.x+2;j<r.x+b.size;j++){
                    int t=g.ptr[j];
                    need(g.ptr[j+1]==t+1,"invalid diagonal epigraph");
                    row.push_back({g.col[t],-1,t});
                }
            }
            finish(-1);
        }
    }
};

struct Work {
    CSR a;
    int2 *link,*src;
    double *u,*v,*head;
};
__device__ double first(Model p,Metric h,int i){
    double s=0.;
    for(int t=p.ptr[i];t<p.ptr[i+1];++t){
        int j=p.col[t];
        if(j>=p.n&&j>=p.g[p.group[j]].start+2)s+=sq(p.val[t])/h.d[j];
    }
    return s;
}
__global__ void assemble(Model p,Metric h,Work w){
    int i=tid();auto a=w.a;if(i>=a.n)return;
    int start=a.row[i],end=a.row[i+1]-1;
    if(i<p.n){
        int r=w.src[end].x;
        a.val[end]=(r<0?0.:p.val[r])-h.d[i]-first(p,h,i);
        for(int t=start;t<end;t++)a.val[t]=p.val[w.src[t].x];
        return;
    }
    int2 r=w.link[i-p.n];
    Group b=p.g[p.group[r.x]];
    double d=h.d[r.x];
    if(b.kind!=Lorentz){
        a.val[end]=r.y<0?d:d*(h.d[r.y]/(d+h.d[r.y]));
        for(int t=start;t<end;t++)a.val[t]=p.val[w.src[t].x];
        return;
    }
    // With S=diag(-1,I), g=-Sf, H^{-1}=(S+2gg')/d. The repeated
    // head rows cancel in B'SB. The only other term is (B'g)(B'g)'.
    const int j=r.x;
    double lead=h.f[j]-h.f[j+1];
    if(h.f[j+1]>.5*h.f[j]){
        double n=1.;
        for(int k=j+2;k<j+b.size;k++)n+=sq(h.f[k]);
        lead=n/(h.f[j]+h.f[j+1]);
    }
    w.head[i-p.n]=lead;
    for(int t=start;t<end;t++){
        int2 s=w.src[t];double val=s.x>=0?lead*p.val[s.x]:0.;
        if(s.y>=0)val=fma(-h.f[j+2+s.y-p.ptr[j+2]],p.val[s.y],val);
        a.val[t]=val;
    }
    a.val[end]=.5*d;
}
__global__ void reduce(Model p,Metric h,Work w,const double *e){
    int i=tid();if(i>=w.a.n)return;
    if(i<p.n){
        double x=e[i];
        for(int t=p.ptr[i];t<p.ptr[i+1];t++){
            int j=p.col[t];if(j<p.n)continue;
            Group b=p.g[p.group[j]];
            if(b.kind!=Lorentz||j==b.start+1)continue;
            double v=j==b.start?e[j+1]-e[j]:e[j];
            x=fma(-p.val[t],v/h.d[j],x);
        }
        w.u[i]=x;
        return;
    }
    int2 r=w.link[i-p.n];int j=r.x;
    Group b=p.g[p.group[j]];
    double x=e[j];
    if(b.kind==Lorentz){
        x=fma(w.head[i-p.n],x,h.f[j+1]*(x-e[j+1]));
        for(int k=j+2;k<j+b.size;k++)x=fma(-h.f[k],e[k],x);
    }else if(r.y>=0)
        x=(h.d[r.y]*x+h.d[j]*e[r.y])/(h.d[j]+h.d[r.y]);
    w.u[i]=x;
}
__global__ void expand(Model p,Metric h,Work w,const double *e,double *out){
    int i=tid();if(i>=w.a.n)return;
    if(i<p.n){out[i]=w.v[i];return;}
    int2 r=w.link[i-p.n];int j=r.x;
    Group b=p.g[p.group[j]];
    double y=w.v[i];
    if(b.kind==Lorentz){
        for(int k=j;k<j+b.size;k++){
            double z=e[k];
            for(int t=p.ptr[k];t<p.ptr[k+1];t++)z=fma(-p.val[t],w.v[p.col[t]],z);
            double a=fma(h.f[k],y,-z/h.d[k]);
            out[k]=k==j?a:-a;
        }
    }else if(r.y>=0){
        double a=h.d[j],c=h.d[r.y],diff=e[j]-e[r.y];
        out[j]=(c*y+diff)/(a+c);out[r.y]=(a*y-diff)/(a+c);
    }else out[j]=y;
}
struct Reduced {
    Work w{};
    double *rhs,*out;
    Model model;
    Metric metric;
    Factor solver;
    void setup(const Data& a,const Layout& layout,Pool& pool,Report& report){
        auto t=Clock::now();
        Pattern host(a,layout);
        int n=int(host.ptr.size())-1;
        w.a={n,copy(pool,host.ptr),copy(pool,host.col),pool.alloc<double>(host.col.size(),true)};
        w.src=copy(pool,host.source);w.link=copy(pool,host.link);
        w.head=pool.alloc<double>(host.link.size());
        rhs=pool.alloc<double>(a.size());out=pool.alloc<double>(a.size());
        w.u=pool.alloc<double>(n);w.v=pool.alloc<double>(n);
        solver.setup(a.n,host.ptr,host.col,w.a,w.v,w.u,pool,false);
        cuda_ok(cudaDeviceSynchronize());report.analysis=elapsed(t);
    }
    void factor(Model p,Metric h,Report &report){
        model=p;metric=h;
        assemble<<<blocks(w.a.n),B>>>(p,h,w);
        solver.factor();++report.factors;
    }
    void solve(Report &report){
        reduce<<<blocks(w.a.n),B>>>(model,metric,w,rhs);
        solver.solve();++report.solves;
        expand<<<blocks(w.a.n),B>>>(model,metric,w,rhs,out);
    }
};
}
