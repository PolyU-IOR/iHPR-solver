#pragma once
#include "epigraph.cuh"

// Eliminate a free epigraph for each small group of cuts. Products with
// the dense normal matrix have dimension equal to the boundary controls.
namespace ihpr_grid::grouped {
struct System {
    Grid g;
    LP lp;
    double *tau, *dt, *v, *w, *delta;

    __device__ double price(int t) const { return g.cost[t] / g.cost[g.t]; }
};

__global__ void start(System s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto &lp = s.lp;
    if (i >= lp.l) return;
    int t = s.g.cut[i].group;
    lp.a[i] = fmax(1., -lp.h[i]);
    lp.p[i] = t < 0 ? 1. / sqrt(double(lp.l)) : s.price(t) / s.g.groups[t].count;
    if (i < lp.d) lp.z[i] = 0;
    if (t >= 0 && i == s.g.groups[t].cut[0]) s.tau[t] = 0;
}

__global__ void residual(System s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto &lp = s.lp;
    Measures m = empty_measure();
    if (i < lp.l) {
        int t = s.g.cut[i].group;
        double r = (lp.rp[i] + (t < 0 ? 0. : s.tau[t]) - lp.h[i]) - lp.a[i];
        lp.rp[i] = r;
        m.rp = fabs(r);
        m.mu = lp.p[i] * lp.a[i];
        s.w[i] = lp.p[i] / lp.a[i];
        m.bad = !(lp.p[i] > 0 && lp.a[i] > 0 && isfinite(m.mu) && isfinite(r) && s.w[i] > 0 &&
                  isfinite(s.w[i]));
        if (t >= 0 && i == s.g.groups[t].cut[0]) {
            const auto &b = s.g.groups[t];
            double sum = 0.;
            for (int a = 0; a < b.count; ++a)
                sum += lp.p[b.cut[a]];
            m.rd = fabs(sum - s.price(t));
            m.bad |= !isfinite(m.rd);
        }
    }
    if (i < lp.d) {
        m.rd = fmax(m.rd, fabs(lp.rd[i]));
        m.bad |= !isfinite(lp.rd[i]);
    }
    reduce(m, lp.steps + blockIdx.x);
}

// Weighted pairwise differences preserve small contributions from inactive
// members even when one active weight nearly equals the sum of the group.
__global__ void columns(System s) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    auto &lp = s.lp;
    if (j >= lp.l * lp.d) return;
    int i = j % lp.l, t = s.g.cut[i].group;
    double val = lp.G[j];
    if (t >= 0) {
        const auto &b = s.g.groups[t];
        double sum = 0., diff = 0.;
        for (int a = 0; a < b.count; ++a) {
            int k = b.cut[a];
            sum += s.w[k];
            diff += s.w[k] * (val - lp.G[j - i + k]);
        }
        val = diff / sum;
    }
    lp.W[j] = sqrt(s.w[i]) * val;
}

__global__ void center(System s, double target, bool correct) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto &lp = s.lp;
    if (i < lp.l) {
        double kappa = correct ? target - lp.da[i] * lp.dp[i] : 0.;
        s.v[i] = kappa / lp.p[i] - lp.rp[i];
    }
}

__global__ void right_hand_side(System s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.lp.l) return;
    int t = s.g.cut[i].group;
    if (t < 0) {
        s.lp.q[i] = s.w[i] * s.v[i];
        return;
    }
    const auto &b = s.g.groups[t];
    double sum = 0., diff = 0.;
    for (int a = 0; a < b.count; ++a) {
        int k = b.cut[a];
        sum += s.w[k];
        diff += s.w[k] * (s.v[i] - s.v[k]);
    }
    s.lp.q[i] = (s.w[i] / sum) * (s.price(t) + diff);
}

__global__ void direction(System s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto &lp = s.lp;
    Measures m = empty_measure();
    if (i < lp.l) {
        int t = s.g.cut[i].group;
        double delta = s.delta[i], dt = 0., pay = s.w[i] * delta;
        if (t >= 0) {
            const auto &b = s.g.groups[t];
            double sum = 0., diff = 0., num = 0.;
            for (int a = 0; a < b.count; ++a) {
                int k = b.cut[a];
                double w = s.w[k];
                sum += w;
                diff += w * (delta - s.delta[k]);
                num += w * (s.v[k] - s.delta[k]);
            }
            dt = (num - s.price(t)) / sum;
            if (i == b.cut[0]) s.dt[t] = dt;
            pay = (s.w[i] / sum) * diff;
        }
        double da = delta + dt + lp.rp[i], dp = lp.q[i] - lp.p[i] - pay;
        lp.da[i] = da;
        lp.dp[i] = dp;
        m.bad = !(isfinite(da) && isfinite(dp) && isfinite(dt));
        if (da < 0) m.ap = fmin(1., -lp.a[i] / da);
        if (dp < 0) m.ad = fmin(1., -lp.p[i] / dp);
    }
    reduce(m, lp.steps + blockIdx.x);
}

__global__ void advance(System s, double ap, double ad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto &lp = s.lp;
    if (i < lp.l) {
        int t = s.g.cut[i].group;
        if (t >= 0 && i == s.g.groups[t].cut[0]) s.tau[t] += ap * s.dt[t];
        lp.a[i] += ap * lp.da[i];
        lp.p[i] += ad * lp.dp[i];
    }
    if (i < lp.d) lp.z[i] += ap * lp.dz[i];
}

inline bool minimize(Handles &b, Grid g, double *G, double *h, double *z, double *p) {
    int l = g.nc, d = g.k, nb = blocks(l);
    Buffer<double> a(l), rp(l), rd(d), W(size_t(l) * d), S(d * d), q(l), dz(d), da(l), dp(l);
    Buffer<double> dt(g.n), v(l), w(l), delta(l);
    Buffer<Measures> steps(nb), total(1);
    LP lp{l, d, G, h, z, a.p, p, rp.p, rd.p, W.p, S.p, q.p, dz.p, da.p, dp.p, steps.p, total.p};
    System s{g, lp, z + d + 1, dt.p, v.p, w.p, delta.p};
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
        center<<<nb, nt>>>(s, target, correct);
        right_hand_side<<<nb, nt>>>(s);
        product(true, q.p, dz.p);
        for (auto op : {CUBLAS_OP_N, CUBLAS_OP_T})
            checked(
                ihpr_time::measure(ihpr_time::Linear, [&]{ return cublasDtrsv(b.bl, CUBLAS_FILL_MODE_LOWER, op, CUBLAS_DIAG_NON_UNIT, d, S.p, d, dz.p, 1); }));
        product(false, dz.p, delta.p);
        direction<<<nb, nt>>>(s);
        return collect();
    };
    start<<<nb, nt>>>(s);
    const auto began = std::chrono::steady_clock::now();
    for (int iter = 0; iter < 70; ++iter) {
        ihpr_time::Span iteration_time(ihpr_time::Interior);
        product(false, z, rp.p);
        product(true, p, rd.p);
        residual<<<nb, nt>>>(s);
        Measures now = collect();
        if (now.bad || !(now.mu > 0. && std::isfinite(now.mu))) return false;
        bool good = now.rp < 2e-9 && now.rd < 3e-7 && now.mu < 3e-6;
        if (good) return true;
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() > 12)
            return false;
        columns<<<blocks(l * d), nt>>>(s);
        checked(cublasDgemm(b.bl, CUBLAS_OP_T, CUBLAS_OP_N, d, d, l, &one, W.p, l, W.p, l, &zero, S.p, d));
        apply_ridge<<<blocks(d), nt>>>(lp);
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(b.dn, CUBLAS_FILL_MODE_LOWER, d, S.p, d, work.p, lwork, info.p); }));
        if (info.get() != 0) return false;
        Measures affine = solve(0, false);
        if (affine.bad) return false;
        predict<<<nb, nt>>>(lp, affine.ap, affine.ad);
        double prediction = collect().mu;
        if (!std::isfinite(prediction)) return false;
        double ratio = std::min(1., std::max(0., prediction / now.mu));
        double target = now.mu / l * std::max(0.0001, ratio * ratio * ratio);
        Measures step = solve(target, true);
        if (step.bad || !(step.ap > 1e-12 && step.ad > 1e-12)) return false;
        advance<<<nb, nt>>>(s, .997 * step.ap, .997 * step.ad);
    }
    return false;
}
} // namespace ihpr_grid::grouped
