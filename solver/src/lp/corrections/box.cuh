#pragma once
#include "../structured/common/device.cuh"

// Try a projection onto the box with the same linear objective. Each pass
// consumes the remaining objective change on coordinates with room to move.
// Keep the original device vector until the candidate passes validation.
namespace ihpr_box {
struct Change {
    double objective, decrease, increase;
    int changed, bad;
};
__global__ void project(int n, const double *l, const double *u, const double *c,
                        double *x, double step, Change *out) {
    double delta = 0., down = 0., up = 0.;
    bool changed = false;
    for (long long j = blockIdx.x * blockDim.x + threadIdx.x; j < n;
         j += blockDim.x * gridDim.x) {
        double old = x[j], price = c[j], proposal = old - step * price;
        if (!isfinite(old) || !isfinite(proposal) || l[j] > u[j]) {
            atomicExch(&out->bad, 1);
            continue;
        }
        double v = fmin(u[j], fmax(l[j], proposal));
        changed |= old != v;
        x[j] = v;
        delta += price * (v - old);
        if (price > 0. ? v > l[j] : v < u[j]) down += price * price;
        if (price > 0. ? v < u[j] : v > l[j]) up += price * price;
    }
    for (int i = 16; i; i >>= 1) {
        delta += __shfl_down_sync(~0u, delta, i);
        down += __shfl_down_sync(~0u, down, i);
        up += __shfl_down_sync(~0u, up, i);
    }
    bool any = __any_sync(~0u, changed);
    if (!(threadIdx.x & 31)) {
        if (any) atomicExch(&out->changed, 1);
        atomicAdd(&out->objective, delta);
        atomicAdd(&out->decrease, down);
        atomicAdd(&out->increase, up);
    }
}

inline hprlp::row_sparsify::Validation restore(const LP_info_gpu *a, double *out,
        const double *y, const double *z, double tol, double &extra) {
    using namespace ihpr_device;
    using Clock = std::chrono::steady_clock;
    auto baseline = hprlp::row_sparsify::validate_device(a, out, y, z);
    auto &s = baseline.summary;
    if (!s.valid || baseline.cone_violation != 0. || s.objective_gap >= tol) return baseline;
    auto start = Clock::now();
    auto timer = hprlp::make_scope_exit([&]{ extra += std::chrono::duration<double>(Clock::now()-start).count(); });
    Buffer<Change> stats(1);
    Buffer<double> trial(a->n);
    double *x = trial.p;
    checked(cudaMemcpy(x,out,a->n*sizeof(double),cudaMemcpyDeviceToDevice));
    double gap0 = s.primal_objective - s.dual_objective;
    double band = .8 * tol * (1. + std::abs(s.dual_objective-a->obj_constant));
    double debt = gap0 - std::clamp(gap0,-band,band), step = 0.;
    for (int i = 0; i < 8; ++i) {
        stats.fill(1);
        project<<<std::min(blocks(a->n),1024),256>>>(a->n,a->l,a->u,a->c,x,step,stats.p);
        Change q = stats.get();
        if (q.bad || (!i && !q.changed)) return baseline;
        debt += q.objective;
        if (!std::isfinite(debt)) return baseline;
        if (std::abs(debt) < .02 * tol * (1. + std::abs(s.primal_objective-a->obj_constant))) break;
        double weight = debt > 0. ? q.decrease : q.increase;
        if (!(weight > 0.) || !std::isfinite(weight)) break;
        step = debt / weight;
    }
    auto candidate = hprlp::row_sparsify::validate_device(a,x,y,z);
    auto &v = candidate.summary;
    double gap = std::abs(v.primal_objective - v.dual_objective);
    double scale = 1. + std::max(std::abs(v.primal_objective-a->obj_constant),
                                 std::abs(v.dual_objective-a->obj_constant));
    if (v.valid && candidate.cone_violation == 0. && v.primal_residual < tol &&
        v.objective_gap < tol && gap < tol * scale && v.dual_residual < tol) {
        checked(cudaMemcpy(out,x,a->n*sizeof(double),cudaMemcpyDeviceToDevice));
        std::cout << "Recovery: box projection accepted\n";
        return candidate;
    }
    std::cout << "Recovery: box projection declined " << v.primal_residual << " "
              << v.dual_residual << " " << gap / scale << "\n";
    return baseline;
}
} // namespace ihpr_box
