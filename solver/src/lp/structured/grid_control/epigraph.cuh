#pragma once
#include "model.cuh"

namespace ihpr_grid {
struct Measures {
    double ap, ad, mu, rp, rd;
    int bad;

    __device__ void include(const Measures &b) {
        ap = fmin(ap, b.ap);
        ad = fmin(ad, b.ad);
        mu += b.mu;
        rp = fmax(rp, b.rp);
        rd = fmax(rd, b.rd);
        bad |= b.bad;
    }
};

struct LP {
    int l, d;
    double *G, *h, *z, *a, *p, *rp, *rd;
    double *W, *S, *q, *dz, *da, *dp;
    Measures *steps, *total;
};

__device__ inline Measures empty_measure() {
    return {1, 1, 0, 0, 0, 0};
}

__device__ inline void reduce(Measures v, Measures *out) {
    __shared__ Measures local[nt];
    int j = threadIdx.x;
    local[j] = v;
    __syncthreads();
    for (int n = nt / 2; n; n /= 2) {
        if (j < n) local[j].include(local[j + n]);
        __syncthreads();
    }
    if (!j) *out = local[0];
}

__global__ void finish_measure(LP lp, int n) {
    Measures m = empty_measure();
    for (int i = threadIdx.x; i < n; i += nt)
        m.include(lp.steps[i]);
    reduce(m, lp.total);
}

__global__ void initialize(LP lp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= lp.l) return;
    lp.a[i] = fmax(1., -lp.h[i]);
    lp.p[i] = 1. / sqrt(double(lp.l));
    if (i < lp.d) lp.z[i] = 0;
}

__global__ void evaluate(LP lp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Measures m = empty_measure();
    if (i < lp.l) {
        double r = (lp.rp[i] - lp.h[i]) - lp.a[i];
        lp.rp[i] = r;
        m.rp = fabs(r);
        m.mu = lp.p[i] * lp.a[i];
        m.bad = !(lp.p[i] > 0 && lp.a[i] > 0 && isfinite(m.mu) && isfinite(r));
    }
    if (i < lp.d) {
        m.rd = fabs(lp.rd[i] - double(i == lp.d - 1));
        m.bad |= !isfinite(m.rd);
    }
    reduce(m, lp.steps + blockIdx.x);
}

__global__ void weight_columns(LP lp) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= lp.l * lp.d) return;
    int i = j % lp.l;
    lp.W[j] = lp.G[j] * sqrt(lp.p[i] / lp.a[i]);
}

__global__ void apply_ridge(LP lp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= lp.d) return;
    double &v = lp.S[i * (lp.d + 1)];
    v += 5e-14 * fmax(1., v);
}

__global__ void rhs(LP lp, double target, bool correct) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= lp.l) return;
    double kappa = correct ? target - lp.da[i] * lp.dp[i] : 0.;
    lp.q[i] = (kappa - lp.p[i] * lp.rp[i]) / lp.a[i];
}

__global__ void objective(LP lp) {
    lp.dz[lp.d - 1] -= 1;
}

__global__ void complete_direction(LP lp) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Measures m = empty_measure();
    if (i < lp.l) {
        double p = lp.p[i], a = lp.a[i], delta = lp.da[i];
        double dp = lp.q[i] - p - (p / a) * delta;
        double da = delta + lp.rp[i];
        lp.da[i] = da;
        lp.dp[i] = dp;
        m.bad = !(isfinite(da) && isfinite(dp));
        if (da < 0) m.ap = fmin(1., -a / da);
        if (dp < 0) m.ad = fmin(1., -p / dp);
    }
    reduce(m, lp.steps + blockIdx.x);
}

__global__ void predict(LP lp, double ap, double ad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    Measures m = empty_measure();
    if (i < lp.l) m.mu = (lp.a[i] + ap * lp.da[i]) * (lp.p[i] + ad * lp.dp[i]);
    reduce(m, lp.steps + blockIdx.x);
}

__global__ void take_step(LP lp, double ap, double ad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < lp.l) {
        lp.a[i] += ap * lp.da[i];
        lp.p[i] += ad * lp.dp[i];
    }
    if (i < lp.d) lp.z[i] += ap * lp.dz[i];
}

inline bool minimize(Handles &b, Grid g, double *G, double *h, double *z, double *p, bool tight = false) {
    int l = g.nc, d = g.k + 1, nb = blocks(l);
    Buffer<double> a(l), rp(l), rd(d), W(size_t(l) * d), S(d * d), q(l), dz(d), da(l), dp(l);
    Buffer<Measures> steps(nb), total(1);
    LP lp{l, d, G, h, z, a.p, p, rp.p, rd.p, W.p, S.p, q.p, dz.p, da.p, dp.p, steps.p, total.p};
    Buffer<int> info(1);
    int lwork = 0;
    checked(cusolverDnDpotrf_bufferSize(b.dn, CUBLAS_FILL_MODE_LOWER, d, S.p, d, &lwork));
    Buffer<double> work(std::max(1, lwork));
    const double one = 1, zero = 0;
    auto collect = [&]() {
        finish_measure<<<1, nt>>>(lp, nb);
        return total.get();
    };
    auto product = [&](bool trans, double *x, double *y) {
        checked(cublasDgemv(b.bl, trans ? CUBLAS_OP_T : CUBLAS_OP_N, l, d, &one, G, l, x, 1, &zero, y, 1));
    };
    auto solve = [&](double target, bool correct) {
        rhs<<<nb, nt>>>(lp, target, correct);
        product(true, q.p, dz.p);
        objective<<<1, 1>>>(lp);
        for (auto op : {CUBLAS_OP_N, CUBLAS_OP_T})
            checked(
                ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(b.bl, CUBLAS_FILL_MODE_LOWER, op, CUBLAS_DIAG_NON_UNIT, d, S.p, d, dz.p, 1); }));
        product(false, dz.p, da.p);
        complete_direction<<<nb, nt>>>(lp);
        return collect();
    };
    initialize<<<nb, nt>>>(lp);
    const auto began = std::chrono::steady_clock::now();
    for (int iter = 0; iter < 70; ++iter) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        product(false, z, rp.p);
        product(true, p, rd.p);
        evaluate<<<nb, nt>>>(lp);
        Measures now = collect();
        if (now.bad || !std::isfinite(now.mu)) return false;
        bool good = now.rp < 1e-8 && now.rd < 2e-7 && now.mu < (tight ? 1e-10 : 2e-6);
        if (good) return true;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() > 12)
            return false;
        weight_columns<<<blocks(l * d), nt>>>(lp);
        checked(cublasDgemm(b.bl, CUBLAS_OP_T, CUBLAS_OP_N, d, d, l, &one, W.p, l, W.p, l, &zero, S.p, d));
        apply_ridge<<<blocks(d), nt>>>(lp);
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(b.dn, CUBLAS_FILL_MODE_LOWER, d, S.p, d, work.p, lwork, info.p); }));
        if (info.get() != 0) return false;
        Measures affine = solve(0, false);
        if (affine.bad) return false;
        predict<<<nb, nt>>>(lp, affine.ap, affine.ad);
        double ratio = std::min(1., std::max(0., collect().mu / now.mu));
        double target = now.mu / l * std::max(0.0001, ratio * ratio * ratio);
        Measures step = solve(target, true);
        if (step.bad || !(step.ap > 1e-12 && step.ad > 1e-12)) return false;
        take_step<<<nb, nt>>>(lp, .997 * step.ap, .997 * step.ad);
    }
    return false;
}
} // namespace ihpr_grid
