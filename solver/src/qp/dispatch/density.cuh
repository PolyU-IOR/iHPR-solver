#pragma once
namespace gd {
inline bool affine_ball(const Model& p){
    size_t h=p.qc.diagonal.nnz;
    return p.qc.count==1&&!p.Q.nnz&&!p.qc.linear.nnz&&h&&h<p.Q.ncol&&
           h<=p.A.nrow-p.qc.cone_dim&&p.Q.ncol+p.A.nrow<(1u<<22)&&
           p.A.nnz>=32*(p.Q.ncol+p.A.nrow);
}
inline bool use_dense(const Model& p){
    size_t n=p.Q.ncol,m=p.A.nrow-p.qc.cone_dim+p.qc.count;
    return n&&m&&p.qc.count<=64&&n<=16384&&m<=16384&&
           ((n+m)*(n+m)+n*n)<=(1u<<28)&&
           32*(p.Q.nnz+p.A.nnz)>=n*(n+m);
}
}
