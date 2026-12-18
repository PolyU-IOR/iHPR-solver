#pragma once
#include "residual.cuh"

namespace ihpr_lad {
// Differentiating q |r| gives q (2p-1) with the fraction p in [0,1].
// Keep this gradient centered throughout, including the stationarity test.
// Compensate the small difference between large observed and fitted values.
__device__ inline double deviation(State s, int i) {
    double a = -s.rows[i].f, err = 0.;
    for (int j = 0; j < s.k; ++j) {
        const double coeff = s.B[i + j * s.m], v = s.cols[j].x;
        double p = __dmul_rn(coeff, v), sum = __dadd_rn(a, p), part = __dsub_rn(sum, a);
        err += fma(coeff, v, -p) + ((a - (sum - part)) + (p - part));
        a = sum;
    }
    return a + err;
}

__global__ void origin(State s) {
    int j = threadIdx.x;
    if (j >= s.k) return;
    auto &c = s.cols[j];
    c.x = s.dx[j];
    c.g /= s.stats->scale;
    if (!(isfinite(c.x) && isfinite(c.g) && c.x > c.lo && c.x < c.hi)) atomicExch(&s.stats->fail, 25);
}

__global__ void init(State s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m) return;
    Row &r = s.rows[i];
    r.w /= s.stats->scale;
    double b = r.deviation = deviation(s, i);
    r.u = 1 + fmax(0., b);
    r.v = 1 + fmax(0., -b);
    r.p = r.o = .5;
    if (!(r.w >= 1e-10 && isfinite(b))) atomicExch(&s.stats->fail, 6);
}

__global__ void row_system(State s, bool correct) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m) return;
    Row &r = s.rows[i];
    if (!correct) {
        if (s.stats->mu > 1.e-6) r.deviation = deviation(s, i);
        double b = r.deviation;
        s.bz[i] = (b - r.u) + r.v;
        r.div = 1.0 / (r.u / r.o + r.v / r.p);
        r.ku = -r.u;
        r.kv = -r.v;
    } else {
        const double t = s.stats->centering / r.w;
        r.ku = (t + r.du * r.dp) / r.o - r.u;
        r.kv = (t - r.dv * r.dp) / r.p - r.v;
    }
    r.off = (s.bz[i] - r.ku + r.kv) * r.div;
    s.rhs[i] = r.w * (.5 * (r.p - r.o) + r.off);
}

// For all resolved singular directions use y = Sigma V' dx as coordinate.
// For the others keep physical nullspace motion. The original LP never
// loses a column. Only the step has a truncated data Jacobian.
__global__ void whiten(State s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m * s.k) return;
    const int j = i / s.m, t = i % s.m;
    bool keep = s.singular[j] > 4.44e-16 * s.m * s.singular[0];
    if (!keep) {
        s.rot[i] = 0.;
        if (!t) atomicMin(s.rank, j);
    } else if (t < s.k) {
        s.vt[j + t * s.k] /= s.singular[j];
    }
}

__global__ void weighted(State s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    // QR of [sqrt(W) B; sqrt(D_box)] preserves small directions
    // suppressed by a diagonal ridge on the normal equations.
    const int ld = s.m + s.k, j = i / ld, t = i % ld;
    if (j >= s.k) return;
    if (t < s.m) {
        Row &r = s.rows[t];
        s.WB[i] = s.rot[t + s.m * j] * sqrt(r.w * r.div);
    } else {
        const Col &c = s.cols[t - s.m];
        s.WB[i] = s.vt[j + (t - s.m) * s.k] * sqrt(c.l / (c.x - c.lo) + c.r / (c.hi - c.x));
    }
}

__global__ void audit_gradient(State s) {
    __shared__ double scratch[N];
    int j = blockIdx.x, t = threadIdx.x;
    double sum = 0;
    for (int i = t; i < s.m; i += N) {
        const Row &r = s.rows[i];
        sum = fma(s.B[i + s.m * j], r.w * (.5 * (r.p - r.o)), sum);
    }
    scratch[t] = sum;
    __syncthreads();
    for (int w = N / 2; w; w /= 2) {
        if (t < w) scratch[t] += scratch[t + w];
        __syncthreads();
    }
    if (!t) {
        const Col &c = s.cols[j];
        double err = fabs((scratch[0] + c.g) - c.l + c.r) / (1 + fabs(c.g));
        atomicMax(reinterpret_cast<unsigned long long *>(&s.stats->stationarity),
                  static_cast<unsigned long long>(__double_as_longlong(err)));
    }
}

__global__ void add_diagonal(State s, bool correct) {
    int j = threadIdx.x;
    if (j >= s.k) return;
    Col &c = s.cols[j];
    double a = c.x - c.lo, b = c.hi - c.x;
    if (!correct) {
        c.kl = -c.l;
        c.kr = -c.r;
        if (!j) s.stats->stationarity = 0;
    } else {
        double t = s.stats->centering;
        c.kl = (t - c.dl * c.dx) / a - c.l;
        c.kr = (t + c.dr * c.dx) / b - c.r;
    }
    s.dx[j] = -c.g + c.l - c.r + c.kl - c.kr;
}

__global__ void direction(State s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.m) {
        Row &r = s.rows[i];
        r.dp = s.prod[i] * r.div + r.off;
        r.du = r.ku + (r.u / r.o) * r.dp;
        r.dv = r.kv - (r.v / r.p) * r.dp;
        if (!(isfinite(r.dp) && isfinite(r.du) && isfinite(r.dv))) atomicExch(&s.stats->fail, 7);
    }
    if (i < s.k) {
        Col &c = s.cols[i];
        c.dx = s.dx[i];
        c.dl = c.kl - c.l * c.dx / (c.x - c.lo);
        c.dr = c.kr + c.r * c.dx / (c.hi - c.x);
        if (!(isfinite(c.dl) && isfinite(c.dr) && isfinite(c.dx))) atomicExch(&s.stats->fail, 8);
    }
}

__device__ inline double shorten(double a, double x, double d) {
    return d < 0 ? fmin(a, -x / d) : a;
}

__global__ void lengths(State s, bool correct) {
    __shared__ double ap[N], ad[N], cm[N], ca[N], er[N];
    int t = threadIdx.x;
    double a = 1, b = 1, e = 0;
    for (int i = t; i < s.m; i += N) {
        const Row &r = s.rows[i];
        a = shorten(shorten(a, r.u, r.du), r.v, r.dv);
        b = shorten(shorten(b, r.p, r.dp), r.o, -r.dp);
        e = fmax(e, fabs(s.bz[i]));
    }
    if (t < s.k) {
        const Col &c = s.cols[t];
        a = shorten(shorten(a, c.x - c.lo, c.dx), c.hi - c.x, -c.dx);
        b = shorten(shorten(b, c.l, c.dl), c.r, c.dr);
    }
    ap[t] = a;
    ad[t] = b;
    er[t] = e;
    __syncthreads();
    for (int w = N / 2; w; w /= 2) {
        if (t < w) {
            ap[t] = fmin(ap[t], ap[t + w]);
            ad[t] = fmin(ad[t], ad[t + w]);
            er[t] = fmax(er[t], er[t + w]);
        }
        __syncthreads();
    }
    if (correct) {
        if (!t) {
            s.stats->ap = fmin(1., .997 * ap[0]);
            s.stats->ad = fmin(1., .997 * ad[0]);
        }
        return;
    }
    a = ap[0];
    b = ad[0];
    double mu = 0, aff = 0;
    for (int i = t; i < s.m; i += N) {
        const Row &r = s.rows[i];
        mu += r.w * (r.u * r.o + r.v * r.p);
        aff += r.w * ((r.u + a * r.du) * (r.o - b * r.dp) + (r.v + a * r.dv) * (r.p + b * r.dp));
    }
    if (t < s.k) {
        const Col &c = s.cols[t];
        mu += (c.x - c.lo) * c.l + (c.hi - c.x) * c.r;
        aff += (c.x - c.lo + a * c.dx) * (c.l + b * c.dl) + (c.hi - c.x - a * c.dx) * (c.r + b * c.dr);
    }
    cm[t] = mu;
    ca[t] = aff;
    __syncthreads();
    for (int w = N / 2; w; w /= 2) {
        if (t < w) {
            cm[t] += cm[t + w];
            ca[t] += ca[t + w];
        }
        __syncthreads();
    }
    if (!t) {
        double p = fmax(0., fmin(1., ca[0] / cm[0]));
        s.stats->mu = cm[0] / (2 * (s.m + s.k));
        s.stats->centering = fmax(.001, p * p * p) * s.stats->mu;
        s.stats->residual = er[0];
    }
}

__global__ void advance(State s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double a = s.stats->ap, b = s.stats->ad;
    if (i < s.m) {
        Row &r = s.rows[i];
        r.deviation += a * s.prod[i];
        r.u += a * r.du;
        r.v += a * r.dv;
        r.p += b * r.dp;
        r.o -= b * r.dp;
        if (r.p > r.o)
            r.p = 1 - r.o;
        else
            r.o = 1 - r.p;
        if (!(r.u > 0 && r.v > 0 && r.p > 0 && r.o > 0 && isfinite(r.u + r.v)))
            atomicExch(&s.stats->fail, 9);
    }
    if (i < s.k) {
        Col &c = s.cols[i];
        c.x += a * c.dx;
        c.l += b * c.dl;
        c.r += b * c.dr;
        if (c.x == c.hi) c.x = nextafter(c.hi, c.lo);
        if (c.x == c.lo) c.x = nextafter(c.lo, c.hi);
        if (!(c.l > 0 && c.r > 0 && c.x > c.lo && c.x < c.hi && isfinite(c.l + c.r)))
            atomicExch(&s.stats->fail, 10);
    }
}
} // namespace ihpr_lad
