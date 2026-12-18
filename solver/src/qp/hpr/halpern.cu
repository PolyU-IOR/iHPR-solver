// Reflected preconditioned proximal-point iteration, full-state Halpern
// anchoring. All weights, iterates, projections and restart parameters stay
// on device. Input and output have the public, unscaled units.
#include "halpern.cuh"
#include "price.cuh"
#include <cmath>
namespace gd {
namespace {
constexpr int T=256;
constexpr double safety=.95, floor_mass=1.e-12;
#include "../scaling/ruiz.inc.cu"
#include "../kernels/columns.inc.cu"
#include "restart.inc.cu"
}
Halpern::Halpern(const Problem &m,CCDeviceStats &a,bool equilibrate):problem(m),stats(a){
    const Model &p=m.p;
    size_t n=p.Q.ncol,rows=p.A.nrow,k=rows-p.qc.cone_dim+p.num_row_cones;
    auto vector=[&](size_t l){return memory.alloc<double>(l);};
    metric={vector(n),vector(n),vector(n),vector(k),vector(1)};
    state={{vector(n),vector(rows),nullptr},vector(n),vector(n),vector(n),vector(rows)};
    bad=memory.alloc<int>(1,true);
    auto v=vector(n),u=vector(rows);
    init<<<blocks(std::max(n,rows)),T>>>(p,state,v,u,metric.ratio);
    if(equilibrate){
        auto vnew=vector(n),unew=vector(rows);
        for(int pass=0;pass<6;++pass){
            ruiz<<<blocks(std::max(n,k)),T>>>(p,v,u,vnew,unew);
            std::swap(v,vnew);std::swap(u,unew);a.kernel_launches++;
        }
    }
    setup<<<blocks(std::max(n,k)),T>>>(p,metric,v,u,bad);
    cuda_ok(cudaGetLastError());
    a.kernel_launches+=2;
    a.device_bytes=std::max(a.device_bytes,memory.bytes);
}
bool Halpern::prefix(Point trial,int steps){
    auto &p=problem.p;
    size_t ny=p.A.nrow-p.qc.cone_dim+p.num_row_cones;
    const size_t n=p.Q.ncol;
    const bool wideQ=(p.Q.nnz+p.AT.nnz)>32*n;
    price::Plan prices(p);
    for(int j=0;j<steps;++j){
        if(wideQ)wide_cols<<<blocks(n*32),T>>>(p,state,metric,trial,j,j+1==steps,bad);
        else cols<<<blocks(n),T>>>(p,state,metric,trial,j,j+1==steps,bad);
        prices(p,{state.reflected,metric.row,metric.ratio,state.y,state.origin.y,
                  nullptr,trial.y,bad,j,j+1==steps});
        if(j+1!=steps)std::swap(state.current,state.next);
    }
    cuda_ok(cudaGetLastError());
    stats.steps+=steps;
    stats.kernel_launches+=steps*(1+prices.launches());
    if(p.A.nnz){stats.a_calls+=steps;stats.at_calls+=steps;}
    if(p.Q.nnz)stats.q_calls+=steps;
    stats.projections+=steps*(1+int(ny!=0));
    return read_control(bad)==0;
}
void Halpern::restart(Point p,const Grade *g,bool adapt){
    auto &m=problem.p;
    reset<<<blocks(std::max(m.A.nrow,m.Q.ncol)),T>>>(m,state,metric,p,g,adapt,int(stats.steps));
    cuda_ok(cudaGetLastError());
    ++stats.kernel_launches;
}
}
