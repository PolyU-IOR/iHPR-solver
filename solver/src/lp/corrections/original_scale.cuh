#pragma once
#include "../structured/common/device.cuh"
#include "../structured/common/policy.cuh"

// A cheap screen on the reduced residuals. Elimination changes the norms
// and can amplify errors, so this never certifies a lifted solution.
namespace ihpr_scale {
struct Limits {
    double b2, c2, bmax, cmax;
    int costs;
};

__global__ void measure(int m, int n, const double *lo, const double *hi,
                        const double *cost, Limits *out) {
    double b = 0., c = 0., b2 = 0., c2 = 0.;
    int nz = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < max(m,n);
         i += blockDim.x * gridDim.x) {
        if (i < m) {
            double r = fmax(isfinite(lo[i]) ? fabs(lo[i]) : 0.,
                            isfinite(hi[i]) ? fabs(hi[i]) : 0.);
            b = fmax(b, r);
            b2 += r * r;
        }
        if (i < n) {
            double t = cost[i];
            nz += t != 0.;
            c = fmax(c, fabs(t));
            c2 += t * t;
        }
    }
    for (int i = 16; i; i >>= 1) {
        b = fmax(b, __shfl_down_sync(~0u,b,i));
        c = fmax(c, __shfl_down_sync(~0u,c,i));
        b2 += __shfl_down_sync(~0u,b2,i);
        c2 += __shfl_down_sync(~0u,c2,i);
        nz += __shfl_down_sync(~0u,nz,i);
    }
    if (!(threadIdx.x & 31)) {
        atomicMax(reinterpret_cast<unsigned long long *>(&out->bmax), __double_as_longlong(b));
        atomicMax(reinterpret_cast<unsigned long long *>(&out->cmax), __double_as_longlong(c));
        atomicAdd(&out->b2,b2);
        atomicAdd(&out->c2,c2);
        atomicAdd(&out->costs,nz);
    }
}

struct Screen {
    Limits limits{};
    double offset = 0.;
    int first = -1;
    int rows = 0;
    bool enabled = false, amplified = false, extend = false;

    void prepare(const LP_info_gpu &a) {
        ihpr_device::Buffer<Limits> result(1);
        result.fill(1);
        measure<<<std::min(1024,ihpr_device::blocks(std::max(a.n,a.m))),256>>>(
            a.m, a.n, a.AL, a.AU, a.c, result.p);
        limits = result.get();
        limits.b2 = 1. + std::sqrt(limits.b2);
        limits.c2 = 1. + std::sqrt(limits.c2);
        limits.bmax += 1.;
        limits.cmax += 1.;
        offset = a.obj_constant;
        rows = a.m;
        enabled = std::isfinite(limits.b2) && std::isfinite(limits.c2);
    }

    static double maximum(const HPRLP_workspace_gpu &g, const double *r, int n) {
        int index = 0;
        ihpr_device::checked(cublasIdamax(g.cublasHandle,n,r,1,&index));
        if (index < 1 || index > n) return INFINITY;
        double v;
        ihpr_device::checked(cudaMemcpy(&v,r+index-1,sizeof(v),cudaMemcpyDeviceToHost));
        return std::abs(v);
    }

    bool ready(const HPRLP_workspace_gpu &g, const Scaling_info &s, const HPRLP_residuals &r,
               double tol, int iter, bool diagonal) {
        if (!enabled) return true;
        if (first < 0) {
            first = iter;
            amplified = ihpr_policy::amplified(diagonal,g.m,rows,s.norm_c_org,limits.c2);
            if (amplified && extend) {
                ihpr_time::route("original_scale_continuation");
                std::cout << "Recovery: cost norm gain " << s.norm_c_org / limits.c2
                          << " at " << iter << "\n";
            }
        }
        // Limit extra work on the ordinary path. The face has its own hard
        // cap and must still satisfy original-model validation after lifting.
        const bool condensed = !diagonal && g.m < rows / 2;
        int extra = condensed ? 4 * std::min(first,9000) : std::min(first,diagonal ? 4500 : 12000);
        if (amplified && extend) extra = 12 * std::min(first,10000);
        if (iter - first >= extra) return true;
        double p = r.primal_obj_bar - offset, d = r.dual_obj_bar - offset;
        double rp = r.err_Rp_org_bar * s.norm_b_org, rd = r.err_Rd_org_bar * s.norm_c_org;
        if (std::abs(p-d) >= tol * (1. + std::max(std::abs(p),std::abs(d))) ||
            rp >= tol * limits.b2 || rd >= tol * limits.c2 ||
            (condensed && r.err_Rp_org_bar >= .5 * tol)) return false;
        return (rp < tol * limits.bmax || maximum(g,g.Rp,g.m) * s.b_scale < tol * limits.bmax) &&
               (rd < tol * limits.cmax || maximum(g,g.Rd,g.n) * s.c_scale < tol * limits.cmax);
    }
};
} // namespace ihpr_scale
