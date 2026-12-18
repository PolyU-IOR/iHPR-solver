#pragma once
#include "../../model/cbf.hpp"
#include <algorithm>
#include <climits>
#include <numeric>
#include <cstdio>

namespace conic {
constexpr int clique=6;
struct Piece {int first,size,ext,count,base;};
// An exact sparsity test on the augmented resolvent graph. Interface vertices
// come first, then connected components with their exposed vertices first.
struct Border {
    int width=0,exposed=0,area=0,total=0;
    std::vector<int> order,pos,owner,extid;
    std::vector<Piece> pieces;
    explicit Border(const Data& a){
        total=a.size();
        for(auto g:a.groups)if(g.size>clique){
            need(total<=INT_MAX-258,"dense interface too large");
            total+=2;
        }
        std::vector<int> degree(total),parent(total),cap(total);
        std::vector<char> outer(total),attached(total);
        for(auto e:a.edges){++degree[e.row];++degree[e.col];}
        int peak=*std::max_element(degree.begin(),degree.end());
        auto root=[&](int i){
            while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}
            return i;
        };
        auto connect=[&](int i,int j){
            if(outer[i]||outer[j]){
                if(!outer[i])attached[i]=true;
                if(!outer[j])attached[j]=true;
                return;
            }
            int u=root(i),v=root(j);
            if(u==v)return;
            if(cap[u]<cap[v])std::swap(u,v);
            parent[v]=u;cap[u]+=cap[v];
        };
        // A whole side is a vertex cover. Try this first when it is small
        // and sufficiently dense, including its low-degree constraints.
        bool side=std::min(a.n,a.m)<=4096&&a.n&&a.m&&
                  int64_t(a.edges.size())*8>=int64_t(a.n)*a.m;
        int first=std::max(16,peak/3);
        // Dense columns often mask the residual row degrees. Remove the
        // columns first, then count how many local variables a row connects.
        // The ordinary component-size and storage checks certify the split.
        bool asymmetric=!side&&peak>256&&a.edges.size()>size_t(a.size())*8;
        for(int cutoff=asymmetric?-2:side?-1:first;cutoff<0||cutoff>=2;cutoff=cutoff<0?first:cutoff/2){
            if(cutoff==-2){
                int floor=std::max(32,a.m/128);
                for(int i=0;i<a.n;i++)outer[i]=degree[i]>=floor;
                std::fill(cap.begin(),cap.end(),0);
                for(auto e:a.edges)if(!outer[e.col])++cap[e.row];
                for(int i=a.n;i<total;i++)outer[i]=i>=a.size()||cap[i]>=24;
            }else for(int i=0;i<total;i++)
                outer[i]=i>=a.size()||(cutoff<0?((i<a.n)==(a.n<a.m)):degree[i]>=cutoff);
            int k=int(std::count(outer.begin(),outer.end(),1));
            if(k==0||k>=total)continue;
            if(k>4096&&cutoff<0)continue;
            if(k>4096)break;
            std::iota(parent.begin(),parent.end(),0);
            std::fill(cap.begin(),cap.end(),1);
            std::fill(attached.begin(),attached.end(),0);
            for(auto e:a.edges)connect(e.row,e.col);
            for(auto g:a.groups)if(g.kind>=Lorentz){
                if(g.size<=clique){
                    for(int i=g.start;i<g.start+g.size;i++)
                        for(int j=g.start;j<i;j++)connect(i,j);
                }else for(int i=g.start;i<g.start+g.size;i++)attached[i]=!outer[i];
            }
            int w=*std::max_element(cap.begin(),cap.end());
            if(w>24)continue;
            int m=int(std::count(attached.begin(),attached.end(),1));
            if(!m||int64_t(k)*m>400000000)continue;
            width=k;exposed=m;
            break;
        }
        if(!width)return;
        order.resize(total);pos.resize(total);owner.resize(total);extid.assign(total,-1);
        int start=width,ex=0,k=0;
        for(int i=0;i<total;++i){
            if(outer[i]){order[k]=i;pos[i]=k++;continue;}
            if(root(i)==i){
                need(area<=INT_MAX-cap[i]*cap[i],"dense block storage too large");
                owner[i]=int(pieces.size());
                pieces.push_back({start,cap[i],0,0,area});
                start+=cap[i];area+=cap[i]*cap[i];
            }
        }
        std::fill(cap.begin(),cap.end(),0);
        for(int flag:{1,0})for(int i=0;i<total;i++)if(!outer[i]&&attached[i]==flag){
            int r=root(i);
            owner[i]=owner[r];
            auto& g=pieces[owner[i]];
            int j=g.first+cap[r]++;
            pos[i]=j;order[j]=i;
            g.count+=flag;
        }
        for(auto& g:pieces){
            g.ext=ex;
            for(int j=g.first;j<g.first+g.count;++j)extid[order[j]]=ex++;
        }
        need(ex==exposed&&k==width&&start==total,"invalid partition");
    }
};
}
