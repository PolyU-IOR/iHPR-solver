#pragma once
#include <numeric>
#include <vector>
#include <algorithm>
#include <climits>
#include <memory>

namespace conic {
constexpr int order_limit=16,degree_limit=12;
struct Patch {int first,n,adj,m,base,tri;};
// Symbolic structure of K = [B E; E' C]. B is a disjoint set of
// small interiors and the cliques of E' B^-1 E overlap on C.
struct Front {
    std::vector<Patch> patch;
    std::vector<int> inside,edge,core,scatter,row,col,source;
    int slots=0;
    struct Part {
        int n,m;
        int fringe[degree_limit];
        bool add(int i){
            for(int j=0;j<m;j++)if(fringe[j]==i)return true;
            if(m>=degree_limit)return false;
            fringe[m++]=i;return true;
        }
    };
    explicit Front(const std::vector<int>& ptr,const std::vector<int>& index,int limit,int order,int size){
        const int N=int(ptr.size()-1);
        if(index.size()-N>INT_MAX/2)return;
        // Store only reverse neighbors. Visit lower edges before upper ones.
        std::vector<int> offset(N+1);
        for(int i=0;i<N;i++)for(int k=ptr[i];k<ptr[i+1]-1;k++)
            ++offset[index[k]+1];
        std::partial_sum(offset.begin(),offset.end(),offset.begin());
        auto next=offset;
        std::vector<int> upper(offset[N]);
        for(int i=0;i<N;i++)for(int k=ptr[i];k<ptr[i+1]-1;k++)
            upper[next[index[k]]++]=i;
        auto visit=[&](int i,auto emit){
            for(int k=ptr[i];k<ptr[i+1]-1;k++)emit(index[k]);
            for(int k=offset[i];k<offset[i+1];k++)emit(upper[k]);
        };
        auto degree=[&](int i){
            int d=(ptr[i+1]-ptr[i]-1)+(offset[i+1]-offset[i]);
            return i>=size&&d<=limit ? 0 : d;
        };
        std::vector<int> parent(N,-1);
        std::unique_ptr<Part[]> parts(new Part[N]);
        std::vector<int> first(limit+2),sorted(N);
        for(int i=0;i<N;++i){
            int d=degree(i);
            if(d<=limit)++first[d+1];
        }
        std::partial_sum(first.begin(),first.end(),first.begin());
        int candidates=first.back();
        for(int i=0;i<N;++i){
            int d=degree(i);
            if(d<=limit)sorted[first[d]++]=i;
        }
        auto root=[&](int i){
            while(parent[i]!=i){parent[i]=parent[parent[i]];i=parent[i];}
            return i;
        };
        // Merge a vertex and its adjacent interiors only when both the
        // new front and its Schur update are small.
        for(int q=0;q<candidates;++q){
            int i=sorted[q];
            int roots[degree_limit],count=0;
            Part b{1,0,{}};
            bool ok=true;
            visit(i,[&](int j){
                if(!ok)return;
                if(parent[j]<0){ok=b.add(j);return;}
                int r=root(j);
                if(std::find(roots,roots+count,r)!=roots+count)return;
                roots[count++]=r;
                const auto& p=parts[r];
                b.n+=p.n;
                if(b.n>order){ok=false;return;}
                for(int l=0;l<p.m&&ok;l++)if(p.fringe[l]!=i)ok=b.add(p.fringe[l]);
            });
            if(!ok||(b.m*(b.m-1)>10*b.n&&i<size))continue;
            parts[i]=b;parent[i]=i;
            for(int k=0;k<count;k++)parent[roots[k]]=i;
        }
        auto pos=std::move(sorted);
        // When an auxiliary is exterior, keep its cone heads exterior.
        // Otherwise eliminating it restores a definite principal submatrix.
        for(int i=size;i<N;++i)if(parent[i]<0)
            for(int k=ptr[i];k<std::min(ptr[i+1]-1,ptr[i]+2);++k){
                int j=index[k];
                if(parent[j]>=0)parts[root(j)].n=0;
            }
        for(int i=0;i<N;++i)if(parent[i]>=0)parent[i]=root(i);
        for(int i=0;i<N;++i)if(parent[i]>=0&&!parts[parent[i]].n)parent[i]=-1;
        int64_t area=0,updates=0;
        int roots=0;
        size_t neighbors=0;
        for(int i=0;i<N;++i){
            if(parent[i]<0){pos[i]=int(core.size());core.push_back(i);}
            else if(parent[i]==i){
                auto& b=parts[i];area+=b.n*(b.n+b.m);updates+=b.m*(b.m+1)/2;
                ++roots;neighbors+=b.m;
            }
        }
        if(core.empty()||core.size()*5>size_t(4)*N||area>250000000||updates+index.size()>=INT_MAX)return;
        patch.reserve(roots);edge.reserve(neighbors);
        int start=0,base=0,tri=0;
        for(int i=0;i<N;++i)if(parent[i]==i){
            auto& b=parts[i];
            next[i]=int(patch.size());
            patch.push_back({start,b.n,int(edge.size()),b.m,base,tri});
            start+=b.n;base+=b.n*(b.n+b.m);tri+=b.m*(b.m+1)/2;
            for(int l=0;l<b.m;l++)edge.push_back(pos[b.fringe[l]]);
            std::sort(edge.end()-b.m,edge.end());
            b.n=0;
        }
        inside.resize(start);
        for(int i=0;i<N;i++)if(parent[i]>=0){
            int r=parent[i];
            inside[patch[next[r]].first+parts[r].n++]=i;
        }
        parts.reset();
        slots=int(area);
        int missing=0;
        #pragma omp parallel for reduction(|:missing) if(roots>10000)
        for(int jpatch=0;jpatch<roots;++jpatch){
            const Patch& b=patch[jpatch];
            auto first=edge.begin()+b.adj;
            for(int l=0;l<b.n;l++){
                int i=inside[b.first+l];
                visit(i,[&](int j){
                    if(parent[j]<0&&!std::binary_search(first,first+b.m,pos[j]))missing=1;
                });
            }
        }
        need(!missing,"missing interface edge");
        std::vector<int>().swap(upper);
        scatter.resize(updates);
        // Merge the lower rows of the core and the overlapping cliques.
        int n=int(core.size());
        offset.assign(n+1,0);
        for(int j=0;j<n;j++)
            for(int k=ptr[core[j]];k<ptr[core[j]+1];k++)offset[j+1]+=parent[index[k]]<0;
        for(auto b:patch)for(int l=0;l<b.m;l++)offset[edge[b.adj+l]+1]+=l+1;
        std::partial_sum(offset.begin(),offset.end(),offset.begin());
        next=offset;
        std::vector<std::pair<int,int>> pairs(offset.back());
        for(int j=0;j<n;j++)for(int k=ptr[core[j]];k<ptr[core[j]+1];k++)
            if(parent[index[k]]<0)pairs[next[j]++]={pos[index[k]],k};
        for(auto b:patch)for(int l=0,t=b.tri;l<b.m;l++)
            for(int j=0;j<=l;j++)pairs[next[edge[b.adj+l]]++]={edge[b.adj+j],-1-t++};
        row.resize(n+1);
        #pragma omp parallel for if(n>10000)
        for(int i=0;i<n;++i){
            std::sort(pairs.begin()+offset[i],pairs.begin()+offset[i+1]);
            int count=0;
            for(int k=offset[i];k<offset[i+1];++k)
                count+=k==offset[i]||pairs[k].first!=pairs[k-1].first;
            row[i+1]=count;
        }
        std::partial_sum(row.begin(),row.end(),row.begin());
        col.resize(row.back());source.assign(row.back(),-1);
        #pragma omp parallel for if(n>10000)
        for(int i=0;i<n;++i){
            int q=row[i]-1;
            for(int k=offset[i];k<offset[i+1];++k){
                auto [j,s]=pairs[k];
                if(k==offset[i]||j!=col[q])col[++q]=j;
                if(s>=0)source[q]=s;else scatter[-1-s]=q;
            }
        }
    }
};
}
