#pragma once
#include "../structured/common/device.cuh"
#include "original_scale.cuh"
#include "box.cuh"
#include "homogeneous_prices.cuh"

namespace ihpr_face {
using ihpr_device::Buffer;

struct Incidence {
    int short_balance, aggregate, other;
};

struct Count {
    int two, three;
};

__global__ void gather(int m, const int *p, const int *idx, const double *nz, const double *b,
                       const double *h, Incidence *d) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= m) return;
    int k = p[i], end = p[i + 1], len = end - k;
    bool agg = (b[i] == 0. && h[i] == 0. && len >= 128);
    bool balance = (b[i] == h[i] && isfinite(b[i]) && len <= 32);
    for (long long q = (long long)k + (threadIdx.x & 31); q < end; q += 32) {
        auto &e = d[idx[q]];
        if (agg && nz[q] < -1000.)
            atomicAdd(&e.aggregate, 1);
        else if (balance && fabs(nz[q]) == 1.)
            atomicAdd(&e.short_balance, 1);
        else
            atomicExch(&e.other, 1);
    }
}

__global__ void fix(int n, const double *c, const double *lo, double *hi, const Incidence *d, Count *stats,
                    int *mask) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n || c[j] != 0. || lo[j] != 0. || !(isinf(hi[j]) && hi[j] > 0.)) return;
    auto e = d[j];
    if (e.short_balance != 1 || e.other || e.aggregate < 1 || e.aggregate > 2) return;
    if (mask) {
        hi[j] = 0.;
        mask[j] = 1;
        return;
    }
    atomicAdd(e.aggregate == 1 ? &stats->two : &stats->three, 1);
}

// The sole positive term in a homogeneous equation of nonnegative
// variables is nonnegative by implication. If all the negative terms
// are temporary zeros, moving the price to this equality prevents the
// lower bound of the aggregate from absorbing their reduced costs.
__global__ void pivot(int nrows, const int *p, const int *idx, const double *nz, const double *b,
                      const double *h, const double *lo, const double *hi, const Incidence *d,
                      int *release) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrows || b[i] != 0. || h[i] != 0. || p[i + 1] - p[i] < 128) return;
    int pivot_col = -1;
    for (int k = p[i]; k < p[i + 1]; ++k) {
        int j = idx[k];
        if (lo[j] != 0.) return;
        if (nz[k] > 0. && pivot_col < 0 && hi[j] > 0.)
            pivot_col = j;
        else if (!(nz[k] < -1000. && hi[j] == 0. && d[j].aggregate == 1 && d[j].short_balance == 1 &&
                   d[j].other == 0))
            return;
    }
    if (pivot_col >= 0) atomicExch(release + pivot_col, 1);
}

__global__ void unbind(int n, double *lo, const int *release) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && release[j]) {
        lo[j] = -INFINITY;
    }
}

// Presolve can assign a price to a side absent from the original box.
// Remove it exactly, then recompute stationarity and both objectives.
__global__ void restore_domain(int n, const double *lo, const double *hi, double *v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i<n) v[i]=ihpr_policy::price(v[i],0.,lo[i],hi[i],0.);
}

__global__ void lift(int n, const double *lo, const double *hi, const double *z, double *x,
                     const int *fixed, int *bad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (!isfinite(x[i]) || !isfinite(z[i]) ||
        (fixed[i] && (lo[i] != 0. || !isinf(hi[i]) || hi[i] < 0. || x[i] != 0. || !(z[i] > 0.)))) {
        atomicExch(bad, 1);
        return;
    }
    x[i] = fmin(hi[i], fmax(lo[i], x[i]));
}

// Recompute the actual column stationarity on just the proposed lower
// face. A dual feasible for the shortened problem alone is insufficient.
__global__ void charge(int m, const int *p, const int *idx, const double *nz, const double *y,
                       const int *fixed, double *price) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= m) return;
    for (long long k = (long long)p[i] + (threadIdx.x & 31); k < p[i + 1]; k += 32) {
        int j = idx[k];
        if (fixed[j]) atomicAdd(price + j, -nz[k] * y[i]);
    }
}

__global__ void check_price(int n, const double *z, const double *price, const int *fixed, int *bad) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && fixed[j] &&
        (!(price[j] > 0.) || !isfinite(price[j]) || fabs(z[j] - price[j]) > 1.e-10 * (1. + fabs(z[j]))))
        atomicExch(bad, 1);
}

struct Trial {
    Buffer<int> fixed;
    double extra = 0., tolerance;
    bool accepted = false, priced = false;

    ihpr_scale::Screen &screen;
    Trial(double tol, ihpr_scale::Screen &s) : tolerance(tol), screen(s) {}

    static void prepare(void *opaque, const LP_info_gpu &a) {
        auto &self = *static_cast<Trial *>(opaque);
        if (!a.A || !a.A->rowPtr || a.n < 128 || a.m < 2 || a.n >= (1 << 29) || a.m >= (1 << 29)) return;
        const int n = a.n;
        self.screen.prepare(a);
        if (self.screen.limits.costs != 1) return;
        Buffer<Incidence> d(n);
        d.fill(n);
        Buffer<Count> stats(1);
        stats.fill(1);
        gather<<<(a.m + 7) / 8, 256>>>(a.m, a.A->rowPtr, a.A->colIndex, a.A->value, a.AL, a.AU, d.p);
        fix<<<ihpr_device::blocks(n), 256>>>(n, a.c, a.l, a.u, d.p, stats.p, nullptr);
        auto hit = stats.get();
        if (!hit.two || !hit.three) return;
        self.fixed.allocate(n);
        self.fixed.fill(n);
        Buffer<int> mask(n);
        mask.fill(n);
        hprlp_face_hook->active = true;
        fix<<<ihpr_device::blocks(n), 256>>>(n, a.c, a.l, a.u, d.p, nullptr, self.fixed.p);
        pivot<<<ihpr_device::blocks(a.m), 256>>>(a.m, a.A->rowPtr, a.A->colIndex, a.A->value, a.AL, a.AU,
                                                 a.l, a.u, d.p, mask.p);
        unbind<<<ihpr_device::blocks(n), 256>>>(n, a.l, mask.p);
        ihpr_device::checked(cudaGetLastError());
    }

    static hprlp::row_sparsify::Validation restore(void *opaque, const LP_info_gpu *a,
                                                    double *x, double *y, double *z) {
        auto &self = *static_cast<Trial *>(opaque);
        if (!x || !y || !z) return {};
        if (!self.fixed.p) {
            auto result = ihpr_box::restore(a,x,y,z,self.tolerance,self.extra);
            if (result.summary.dual_residual > ihpr_policy::price_repair_threshold) {
                auto start = std::chrono::steady_clock::now();
                ihpr_time::route("implied_zero_reconstruction");
                self.priced = ihpr_zero_price::reconstruct(*a,x,y,z,result,self.tolerance);
                std::cout << "Recovery: implied zero prices " << (self.priced ? "candidate" : "declined")
                          << " " << result.summary.dual_residual << "\n";
                self.extra += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            }
            return result;
        }
        if (!a->A->rowPtr) return {};
        auto start = std::chrono::steady_clock::now();
        const int n = a->n, m = a->m;
        Buffer<double> price(n);
        price.fill(n);
        Buffer<int> bad(1);
        bad.fill(1);
        restore_domain<<<ihpr_device::blocks(m),256>>>(m,a->AL,a->AU,y);
        restore_domain<<<ihpr_device::blocks(n),256>>>(n,a->l,a->u,z);
        lift<<<ihpr_device::blocks(n), 256>>>(n, a->l, a->u, z, x, self.fixed.p, bad.p);
        charge<<<(m + 7) / 8, 256>>>(m, a->A->rowPtr, a->A->colIndex, a->A->value, y, self.fixed.p,
                                     price.p);
        check_price<<<ihpr_device::blocks(n), 256>>>(n, z, price.p, self.fixed.p, bad.p);
        ihpr_device::checked(cudaGetLastError());
        auto validation = hprlp::row_sparsify::validate_device(a, x, y, z);
        auto &s = validation.summary;
        int invalid = bad.get();
        if (!ihpr::detail::unified_lp_log)
            std::printf("Recovery: lifted face %d rp %.5e rd %.5e gap %.5e cone %.5e\n",
                        invalid,s.primal_residual,s.dual_residual,s.objective_gap,validation.cone_violation);
        self.accepted = !invalid && s.lifted.passes(self.tolerance);
        self.extra = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return validation;
    }
};
} // namespace ihpr_face
