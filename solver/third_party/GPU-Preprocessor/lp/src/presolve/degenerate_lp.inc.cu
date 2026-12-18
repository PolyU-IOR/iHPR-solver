// Included by gpu_presolve.cu; exceptional-exit validation and zero-nnz solve.
namespace degenerate_detail {
template<class T> struct Buffer {
  T* p = nullptr;
  explicit Buffer(std::size_t n) {
    if (n) throw_if_cuda_error(cudaMalloc(&p, sizeof(T)*n), "degenerate LP allocation");
  }
  ~Buffer() { if (p) cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
__global__ void offsets(const NnzOffset* ptr, int rows, NnzOffset nnz, int* bad) {
  const auto i = std::int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i > rows) return;
  if (ptr[i] < 0 || ptr[i] > nnz || (i == 0 && ptr[i] != 0) ||
      (i == rows && ptr[i] != nnz) || (i < rows && ptr[i] > ptr[i+1])) atomicOr(bad, 1);
}
__global__ void entries(const int* col, const double* val, NnzOffset nnz, int n, int* bad) {
  const auto i = std::int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i < nnz && (col[i] < 0 || col[i] >= n || !isfinite(val[i]))) atomicOr(bad, 1);
}
__global__ void map_indices(const std::int32_t* ids, int count, int original, int* bad) {
  const auto i=std::int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count && (ids[i]<0 || ids[i]>=original)) atomicOr(bad,1);
}
__global__ void fields(const double* lo, const double* up, const double* c,
                       int n, bool constant_rows, double feasibility_tol, double* x, double* z, int* flags) {
  const auto i = std::int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double l=lo[i], u=up[i], cost=c ? c[i] : 0.;
  if (isnan(l) || isnan(u) || l == INFINITY || u == -INFINITY || !isfinite(cost)) {
    atomicOr(flags, 1); return;
  }
  const double violation=fmax(l-u,constant_rows ? fmax(l,-u) : 0.);
  if (violation > 0.) atomicOr(flags,violation > feasibility_tol ? 2 : 8);
  if (!x) return;
  double value=fmin(fmax(0.,l),u);
  if (cost > 0.) {
    if (!isfinite(l)) atomicOr(flags, 4); else value=l;
  } else if (cost < 0.) {
    if (!isfinite(u)) atomicOr(flags, 4); else value=u;
  }
  x[i]=value; if(z)z[i]=cost;
}
bool matrix(const DeviceCsrMatrix& a, int* bad) {
  if (a.rows < 0 || a.cols < 0 || a.nnz < 0 ||
      (a.rows && !a.rowPtr) || (a.nnz && (!a.rows || !a.cols || !a.colVal || !a.nzVal))) return false;
  if (a.rowPtr) offsets<<<a.rows/256+1,256>>>(a.rowPtr,a.rows,a.nnz,bad);
  if (a.nnz) entries<<<checked_launch_blocks(a.nnz,256),256>>>(a.colVal,a.nzVal,a.nnz,a.cols,bad);
  return true;
}
int inspect(const LPInfoGpu& lp, bool constant_rows, double* x=nullptr, double* z=nullptr, double feasibility_tol=0.) {
  const auto& a=lp.A;
  if (!std::isfinite(lp.obj_constant) || (a.rows && (!lp.AL || !lp.AU)) ||
      (a.cols && (!lp.c || !lp.l || !lp.u))) return 1;
  Buffer<int> flags(1);
  throw_if_cuda_error(cudaMemset(flags.p,0,sizeof(int)),"degenerate LP flags");
  if (!matrix(a,flags.p)) return 1;
  if (a.nnz && (lp.AT_leading_slack != 0 || lp.AT_slack_after != nullptr || lp.AT.rows != a.cols || lp.AT.cols != a.rows || lp.AT.nnz != a.nnz ||
                !matrix(lp.AT,flags.p))) return 1;
  if (a.rows) fields<<<checked_launch_blocks(a.rows,256),256>>>(lp.AL,lp.AU,nullptr,a.rows,constant_rows,feasibility_tol,nullptr,nullptr,flags.p);
  if (a.cols) fields<<<checked_launch_blocks(a.cols,256),256>>>(lp.l,lp.u,lp.c,a.cols,false,feasibility_tol,x,z,flags.p);
  throw_if_cuda_error(cudaGetLastError(),"validate stopped LP");
  int result=0;
  throw_if_cuda_error(cudaMemcpy(&result,flags.p,sizeof(int),cudaMemcpyDeviceToHost),"stopped LP flags");
  return result;
}
} // namespace degenerate_detail

bool validate_stopped_presolve(const GpuPresolveSummary& s) {
  const auto& r=s.record; const auto& a=s.reduced_lp.A;
  if (a.rows < 0 || a.cols < 0 || a.nnz < 0 ||
      s.reduced_rows != a.rows || s.reduced_cols != a.cols || s.reduced_nnz != a.nnz ||
      r.m0 < 0 || r.n0 < 0 || r.m1 != a.rows || r.n1 != a.cols ||
      r.obj_constant_new != s.reduced_lp.obj_constant) return false;
  if (!r.device) {
    if (r.row_red2org.size()!=std::size_t(a.rows) || r.col_red2org.size()!=std::size_t(a.cols)) return false;
    for (auto i:r.row_red2org) if (i<0 || i>=r.m0) return false;
    for (auto j:r.col_red2org) if (j<0 || j>=r.n0) return false;
  }
  validate_device_recovery(r);
  if (r.device) {
    const auto &d=*r.device;
    if ((d.rows.count && !d.rows.data) || (d.cols.count && !d.cols.data)) return false;
    degenerate_detail::Buffer<int> bad(1);
    throw_if_cuda_error(cudaMemset(bad.p,0,sizeof(int)),"stopped recovery map flags");
    if(d.rows.count) degenerate_detail::map_indices<<<checked_launch_blocks(d.rows.count,256),256>>>(d.rows.data,d.rows.count,r.m0,bad.p);
    if(d.cols.count) degenerate_detail::map_indices<<<checked_launch_blocks(d.cols.count,256),256>>>(d.cols.data,d.cols.count,r.n0,bad.p);
    throw_if_cuda_error(cudaGetLastError(),"validate stopped recovery maps");
    int invalid=0;
    throw_if_cuda_error(cudaMemcpy(&invalid,bad.p,sizeof(int),cudaMemcpyDeviceToHost),"stopped recovery maps");
    if(invalid) return false;
  }
  const int flags=degenerate_detail::inspect(s.reduced_lp,false);
  return !(flags&1) && (!a.nnz || !(flags&2));
}

DegenerateLpSolution solve_degenerate_lp(const LPInfoGpu& lp, double feasibility_tol) {
  DegenerateLpSolution out;
  if (!std::isfinite(feasibility_tol) || feasibility_tol < 0 || lp.A.rows < 0 || lp.A.cols < 0 || lp.A.nnz < 0 ||
      ((!lp.A.rows || !lp.A.cols) && lp.A.nnz)) {out.status=DegenerateLpStatus::Invalid;return out;}
  if (lp.A.nnz) return out;
  degenerate_detail::Buffer<double> x(lp.A.cols);
  const int flags=degenerate_detail::inspect(lp,true,x.p,nullptr,feasibility_tol);
  if (flags&1) {out.status=DegenerateLpStatus::Invalid;return out;}
  if (flags&2) {out.status=DegenerateLpStatus::Infeasible;return out;}
  if (flags&8) {out.status=DegenerateLpStatus::Invalid;return out;}
  // A zero-nnz LP with consistent boxes and constant rows is globally feasible.
  if (flags&4) {out.status=DegenerateLpStatus::Unbounded;return out;}
  out.x.resize(lp.A.cols);out.z.resize(lp.A.cols);out.y.assign(lp.A.rows,0.);
  if (lp.A.cols) {
    throw_if_cuda_error(cudaMemcpy(out.x.data(),x.p,sizeof(double)*lp.A.cols,cudaMemcpyDeviceToHost),"degenerate primal");
    throw_if_cuda_error(cudaMemcpy(out.z.data(),lp.c,sizeof(double)*lp.A.cols,cudaMemcpyDeviceToHost),"degenerate dual");
  }
  out.status=DegenerateLpStatus::Optimal;
  return out;
}
