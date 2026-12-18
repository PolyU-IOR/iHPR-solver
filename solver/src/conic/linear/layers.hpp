#pragma once
#include <algorithm>
#include <numeric>
#include <vector>
#include <cmath>

namespace conic::tree {
constexpr int W=6;
struct Pivot {
    int x,y,xx,yy,xy,n,row[W],a[W],b[W],to[W*(W+1)/2];
};
struct Values {
    double xx,yy,xy,a[W],b[W];
};
struct Plan {
    int entries=0;
    std::vector<int> level{0},ptr{0},col,pos;
    std::vector<Pivot> pivots;
    // Lower triangle, diagonal last. Only graph information is needed.
    bool build(int split,const std::vector<int>& row,const std::vector<int>& index){
        int n=int(row.size())-1;
        if(n<1||n>(1<<20)||index.size()>4*size_t(n))return false;
        struct Edge {int j,t;};
        std::vector<std::vector<Edge>> g(n);
        auto add=[&](int i,int j,int t){g[i].push_back({j,t});g[j].push_back({i,t});};
        auto diag=[&](int i){return row[i+1]-1;};
        for(int i=0;i<n;++i){
            if(index[diag(i)]!=i)return false;
            for(int t=row[i];t<diag(i);++t)add(i,index[t],t);
        }
        entries=int(index.size());
        for(int i=0;i<n;++i){
            for(auto e:g[i]){col.push_back(e.j);pos.push_back(e.t);}
            col.push_back(i);pos.push_back(diag(i));ptr.push_back(int(col.size()));
        }
        auto edge=[&](int i,int j){
            for(auto e:g[i])if(e.j==j)return e.t;
            return -1;
        };
        auto drop=[&](int i,int j){
            for(auto& e:g[i])if(e.j==j){e=g[i].back();g[i].pop_back();return;}
        };
        std::vector<int> alive(n),mark(n);
        std::iota(alive.begin(),alive.end(),0);
        pivots.reserve(n);
        while(!alive.empty()){
            int epoch=int(level.size());
            if(epoch>160)return false;
            auto blocked=[&](int i){
                if(mark[i]==epoch||mark[i]<0||g[i].size()>W)return true;
                for(auto e:g[i])if(mark[e.j]==epoch||mark[e.j]<0)return true;
                return false;
            };
            for(int d=0;d<=W;++d)for(int x:alive){
                if(int(g[x].size())!=d||blocked(x))continue;
                int y=-1,small=W+1;
                for(auto e:g[x]){
                    int j=e.j,k=int(g[j].size());
                    if((x<split)==(j<split)||k>=small||blocked(j))continue;
                    int count=d-1;
                    for(auto h:g[j])if(h.j!=x&&edge(x,h.j)<0)++count;
                    if(count<=W){small=k;y=j;}
                }
                Pivot v{};
                v.x=x;v.y=y;v.xx=diag(x);
                if(y>=0){v.yy=diag(y);v.xy=edge(x,y);}
                auto take=[&](int j){
                    mark[j]=epoch;
                    v.row[v.n]=j;v.a[v.n]=edge(j,x);v.b[v.n]=y>=0?edge(j,y):-1;
                    ++v.n;
                };
                for(auto e:g[x])if(e.j!=y)take(e.j);
                if(y>=0)for(auto e:g[y])if(e.j!=x&&edge(e.j,x)<0)take(e.j);
                mark[x]=-1;if(y>=0)mark[y]=-1;
                int t=0;
                for(int r=0;r<v.n;++r){
                    int i=v.row[r];
                    drop(i,x);if(y>=0)drop(i,y);
                    for(int s=0;s<r;++s){
                        int j=v.row[s],u=edge(i,j);
                        if(u<0)add(i,j,u=entries++);
                        v.to[t++]=u;
                    }
                    v.to[t++]=diag(i);
                }
                pivots.push_back(v);
            }
            if(level.back()==int(pivots.size())||entries>int(index.size())+5*n)return false;
            level.push_back(int(pivots.size()));
            auto it=std::remove_if(alive.begin(),alive.end(),[&](int i){return mark[i]<0;});
            if(alive.size()>2048&&int(alive.end()-it)*32<int(alive.size()))return false;
            alive.erase(it,alive.end());
        }
        return true;
    }
};
#ifdef __CUDACC__
#define STAGE __device__ __forceinline__
#else
#define STAGE inline
#endif
STAGE bool factor(const Pivot &p,Values &f,double *a,int split){
    double x=a[p.xx],y=p.y>=0?a[p.yy]:0.,z=p.y>=0?a[p.xy]:0.;
    if(!(p.x<split?x<0.:x>0.)||(p.y>=0&&!(p.y<split?y<0.:y>0.)))return false;
    double det=p.y>=0?fma(x,y,-z*z):x;
    f.xx=(p.y>=0?y:1.)/det;f.xy=-z/det;f.yy=p.y>=0?x/det:0.;
    int k=0;
    for(int i=0;i<p.n;++i){
        double u=p.a[i]>=0?a[p.a[i]]:0.,v=p.b[i]>=0?a[p.b[i]]:0.;
        f.a[i]=fma(f.xx,u,f.xy*v);f.b[i]=fma(f.xy,u,f.yy*v);
        for(int j=0;j<=i;++j){
            double& w=a[p.to[k++]];
            w=fma(-u,f.a[j],fma(-v,f.b[j],w));
        }
    }
    return true;
}
STAGE void forward(const Pivot &p,const Values &f,double *b){
    double x=b[p.x],y=p.y>=0?b[p.y]:0.;
    for(int i=0;i<p.n;++i){
        double &d=b[p.row[i]];
        d=fma(-x,f.a[i],fma(-y,f.b[i],d));
    }
    b[p.x]=fma(f.xx,x,f.xy*y);
    if(p.y>=0)b[p.y]=fma(f.xy,x,f.yy*y);
}
STAGE void backward(const Pivot &p,const Values &f,double *b){
    double x=b[p.x],y=p.y>=0?b[p.y]:0.;
    for(int i=0;i<p.n;++i){
        double t=b[p.row[i]];
        x=fma(-t,f.a[i],x);y=fma(-t,f.b[i],y);
    }
    b[p.x]=x;
    if(p.y>=0)b[p.y]=y;
}
#undef STAGE
}
