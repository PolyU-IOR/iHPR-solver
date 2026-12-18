#pragma once
#include "layers.cuh"

namespace conic {
// Share one backend between the range-space Newton equations and
// the compressed HPR metric. Each is a symmetric quasi-definite system.
struct Factor::State {
    Direct direct;
    tree::Levels tree;
    Condensed blocks;
    double *values,*x,*rhs;
};
Factor::Factor():q(std::make_unique<State>()){}
Factor::~Factor()=default;
void Factor::setup(int n,const std::vector<int>& row,const std::vector<int>& col,
                   CSR a,double *out,double *rhs,Pool& pool,bool local){
    auto &s=*q;
    s.values=a.val;s.x=out;s.rhs=rhs;
    if(a.n<=(1<<20)&&col.size()<=4*size_t(a.n)&&s.tree.setup(n,row,col,a.val,pool))return;
    if(local)s.blocks.init(row,col,pool,a.n,a.row,a.col);
    auto f=s.blocks.s;
    if(f.jobs)s.direct.analyze({f.n,s.blocks.ptr,s.blocks.col,f.val},f.nnz,f.x,f.rhs);
    else s.direct.analyze(a,int(col.size()),out,rhs);
}
void Factor::factor(){
    auto &s=*q;
    if(s.tree.p)return s.tree.update();
    if(s.blocks.s.jobs)s.blocks.form(s.values);
    s.direct.execute(CUDSS_PHASE_FACTORIZATION);
}
void Factor::solve(){
    auto &s=*q;
    if(s.tree.p)return s.tree.solve(s.rhs,s.x);
    if(s.blocks.s.jobs)s.blocks.reduce(s.rhs);
    s.direct.execute(CUDSS_PHASE_SOLVE);
    if(s.blocks.s.jobs)s.blocks.recover(s.rhs,s.x);
}
}
