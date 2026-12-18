// Compile the live predicates with the public model layout, without CUDA.
#include "../../include/ihpr/types.h"
#include <cassert>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <initializer_list>
namespace gd { using Model=HPRQPModel; using std::size_t; }
#include "../../src/qp/dispatch/density.cuh"
int main() {
    using namespace gd;
    size_t cases=0,overlap=0;
    auto test=[&](size_t n,size_t r,size_t q,size_t d,size_t h,size_t a,size_t Q,size_t L){
        Model p{};
        p.Q.ncol=n;p.A.nrow=r;p.qc.count=q;p.qc.cone_dim=d;
        p.qc.diagonal.nnz=h;p.A.nnz=a;p.Q.nnz=Q;p.qc.linear.nnz=L;
        const size_t m=r-d+q;
        const bool ball=q==1 && Q==0 && L==0 && h>=1 && h<n && h<=r-d &&
                         n+r<4194304 && a/32>=n+r;
        const bool dense=n>0 && m>0 && q<65 && n<16385 && m<16385 &&
                         2*n*n+2*n*m+m*m<=268435456 && Q+a>=(n*(n+m)+31)/32;
        assert(affine_ball(p)==ball && use_dense(p)==dense);
        ++cases;
        overlap+=ball && dense;
    };
    for(auto a:{1015u,1016u,1017u,8191u,8192u,8193u})
        test(128,128,1,3,1,a,0,0);
    for(auto n:{0u,1u,2u,127u,128u,129u,8191u,8192u,8193u,16383u,16384u,16385u,4194175u,4194176u,4194177u})
    for(auto r:{3u,4u,127u,128u,129u,16385u,16386u,16387u})
    for(auto q:{0u,1u,2u,63u,64u,65u})
    for(auto h:{0u,1u,2u,124u,125u,126u,127u,128u,129u})
    for(auto Q:{0u,1u}) for(auto L:{0u,1u}) {
        for(auto cut:{size_t(32)*(n+r),(size_t(n)*(n+r-3+q)+31)/32})
            for(int i=-1;i<=1;++i) if(cut || i>=0) test(n,r,q,3,h,cut+i,Q,L);
    }
    for (size_t n=1;n<12000;n+=123) {
        size_t r=1;
        while((n+r)*(n+r)+n*n<=(1u<<28)) ++r;
        for(size_t j=r-1;j<=r+1;++j) test(n,j,0,0,0,100000000,0,0);
    }
    assert(overlap);
    std::printf("density cases=%zu overlap=%zu\n", cases, overlap);
}
