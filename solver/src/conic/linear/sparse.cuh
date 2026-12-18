#pragma once
#include "../state/model.cuh"
#include "border.hpp"
#include "condense.cuh"
#include "direct.hpp"
#include <future>

namespace conic {
struct Metric {
    double *d,*f;
};
__device__ double metric_entry(Group b,Metric h,int i,int j,int sign){
    double coef=i==j;
    if(b.kind>=Lorentz&&b.size<=clique){
        double e=(b.kind==Rotated)?(i<b.start+2&&j<b.start+2):i==b.start;
        // Cancel the identity against the axial term before adding a
        // potentially very small rotated diagonal entry.
        coef=(coef-(b.kind==Rotated?1.:2.)*e)+2*h.f[i]*h.f[j];
    }
    return sign*h.d[i]*coef;
}
struct Pattern {
    std::vector<int> ptr{0},col,src;
    std::vector<int2> duplicates;
    bool rotated=false;
    Pattern(const Data &data,const Graph& s){
        size_t count=data.size()+data.edges.size();
        for(auto g:data.groups)if(g.kind>=Lorentz)
            count+=g.size+(g.kind==Rotated?4:1);
        need(count<INT_MAX-256,"sparse KKT storage too large");
        ptr.reserve(data.size()+1);
        col.reserve(count);src.reserve(count);
        auto add=[&](int j,int index=-1){col.push_back(j);src.push_back(index);};
        auto end=[&](){ptr.push_back(int(col.size()));};
        std::vector<std::pair<int,int>> entries;
        for(int i=0;i<data.size();i++){
            auto b=data.groups[s.group[i]];
            int diag=-1;
            if((data.quadratic||i>=data.n)&&b.kind!=Zero){
                entries.clear();
                for(int k=s.ptr[i];k<s.ptr[i+1];k++){
                    int j=s.col[k];
                    if(i==j)diag=k;
                    if(i<=j)continue;
                    if(data.groups[s.group[j]].kind!=Zero)entries.emplace_back(j,k);
                }
                if(!std::is_sorted(entries.begin(),entries.end()))std::sort(entries.begin(),entries.end());
                for(auto [j,k]:entries){
                    if(ptr.back()<int(col.size())&&col.back()==j)
                        duplicates.push_back(make_int2(int(col.size()-1),k));
                    else add(j,k);
                }
            }
            add(i,diag);end();
        }
        // H = d(2ff' - J). A second pivot on the two rotated heads
        // prevents zero diagonal entries before the Schur update.
        for(int k=0;k<int(data.groups.size());k++){
            auto b=data.groups[k];if(b.kind<Lorentz)continue;
            for(int j=0;j<b.size;j++)add(b.start+j);
            add(int(ptr.size()-1),k);end();
            if(b.kind==Rotated){
                rotated=true;
                add(b.start);add(b.start+1);
                add(int(ptr.size()-1),-1-k);end();
            }
        }
    }
};

__global__ void assemble(Model p,Metric h,CSR a,const int *ref,bool reuse){
    int i=tid();if(i>=a.n)return;
    int start=a.row[i],end=a.row[i+1];
    if(i>=p.N){
        int id=ref[end-1];
        Group b=p.g[id<0?-1-id:id];
        if(id<0){
            a.val[start]=a.val[start+1]=sqrt(h.d[b.start]);
            a.val[end-1]=p.sign(b.start);
            return;
        }
        double scale=sqrt(2*h.d[b.start]);
        for(int k=start;k<end-1;++k)a.val[k]=scale*h.f[a.col[k]];
        a.val[end-1]=-p.sign(b.start);
        return;
    }
    // Pattern ends every physical row with its diagonal.
    int diag=end-1;
    if(!reuse)for(int k=start;k<diag;++k)a.val[k]=p.val[ref[k]];
    Group b=p.g[p.group[i]];
    double t=b.kind==Lorentz&&i==b.start?-1.:1.;
    a.val[diag]=p.sign(i)*h.d[i]*t;
    if(ref[diag]>=0)a.val[diag]+=p.val[ref[diag]];
}
__global__ void add_duplicates(int n,const int2 *pairs,double *a,const double *v){
    int i=tid();if(i<n)atomicAdd(a+pairs[i].x,v[pairs[i].y]);
}
struct Linear {
    CSR a;
    int *ref,ndup;
    int2 *dup;
    double *rhs,*out;
    Direct solver;
    Condensed blocks_,second;
    bool reuse=false;
    void setup(const Data& data,std::future<Pattern>& pending,Pool& pool,Report& report){
        auto start=Clock::now();
        auto host=pending.get();
        reuse=false;
        a={int(host.ptr.size())-1,copy(pool,host.ptr),copy(pool,host.col),pool.alloc<double>(host.col.size(),true)};
        ref=copy(pool,host.src);
        ndup=int(host.duplicates.size());dup=copy(pool,host.duplicates);
        rhs=pool.alloc<double>(a.n,true);out=pool.alloc<double>(a.n,true);
        bool widen=!data.quadratic&&!host.rotated&&a.n>data.size();
        blocks_.init(host.ptr,host.col,pool,data.size(),a.row,a.col,&second,false,widen);
        auto f=blocks_.s;
        if(second.s.jobs){
            ihpr_time::route("nested_schur");
            auto z=second.s;
            solver.analyze({z.n,second.ptr,second.col,z.val},z.nnz,z.x,z.rhs);
        }else if(f.jobs)solver.analyze({f.n,blocks_.ptr,blocks_.col,f.val},f.nnz,f.x,f.rhs);
        else solver.analyze(a,int(host.col.size()),out,rhs);
        if(f.jobs){
            auto z=second.s.jobs?second.s:f;
            ihpr_time::reduced(z.n,z.n,z.nnz);
        }
        cuda_ok(cudaDeviceSynchronize());report.analysis=elapsed(start);
    }
    void factor(Model p,Metric h,Report &report){
        assemble<<<blocks(a.n),B>>>(p,h,a,ref,reuse);
        // Only a condensed solve keeps the fixed scaled input separate from its factors.
        reuse=blocks_.s.jobs&&!p.quadratic&&!ndup;
        if(ndup)add_duplicates<<<blocks(ndup),B>>>(ndup,dup,a.val,p.val);
        if(blocks_.s.jobs)blocks_.form(a.val);
        if(second.s.jobs)second.form(blocks_.s.val);
        solver.execute(CUDSS_PHASE_FACTORIZATION);
        report.factors++;
    }
    void solve(Report &report){
        if(blocks_.s.jobs)blocks_.reduce(rhs);
        if(second.s.jobs)second.reduce(blocks_.s.rhs);
        solver.execute(CUDSS_PHASE_SOLVE);report.solves++;
        if(second.s.jobs)second.recover(blocks_.s.rhs,blocks_.s.x);
        if(blocks_.s.jobs)blocks_.recover(rhs,out);
    }
};
}
