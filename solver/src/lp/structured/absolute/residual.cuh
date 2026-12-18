// Raw boxed least absolute deviations, with one common unpriced cap.
// Accept only after accounting for every row, bound and objective term.
#pragma once
#include "../common/device.cuh"

namespace ihpr_lad {
using ihpr_device::Buffer;
using ihpr_device::Seed;
using ihpr_device::checked;
using ihpr_device::blocks;
constexpr int N = 256;

template <class Model> inline bool plausible(const Model *lp) {
    if (!lp || !lp->A || !lp->A->rowPtr || lp->m % 4) return false;
    int m = lp->m / 4, k = lp->n - 2 * m - 1;
    return m >= 32 && m <= 131072 && k >= 2 && k <= N && k < m && 1LL * k * m <= 8388608 &&
           lp->A->numElements == 1LL * m * (k + 7);
}

struct Row {
    int error, loss, eq, plus, minus;
    double h, f, w, price, deviation;
    double u, v, p, o;
    double ku, kv, div, off;
    double du, dv, dp;
};

struct Col {
    int slot;
    double s, lo, hi, g;
    double x, l, r;
    double kl, kr, dl, dr, dx;
};

struct Stats {
    int fail;
    double scale, mu, stationarity, centering, ap, ad, residual;
};

struct State {
    int m, k;
    Row *rows;
    Col *cols;
    Stats *stats;
    double *B, *WB, *tau, *bz, *rhs, *prod, *dx;
    double *vt, *rot, *singular, *step;
    int *rank;
};

enum Kind { ErrorColumn = -1, LossColumn = -2, UpperEnvelope = -3 };

struct Binding {
    int field, eq, plus, minus, cap, owner;
};

struct Input {
    int n, m;
    const int *ptr, *idx;
    const double *val, *al, *au, *lo, *hi, *cost;
    Binding *bind;
    int *cap;
};

__global__ void classify(State s, Input d) {
    if (blockIdx.x || threadIdx.x) return;
    int core = 0, loss = 0, err = 0, envelope = 0;
    for (int j = 0; j < d.n; ++j) {
        const double l = d.lo[j], u = d.hi[j], c = d.cost[j];
        int t = 0;
        if (!isfinite(c)) {
            s.stats->fail = 1;
            return;
        }
        if (l <= -1e20 && u >= 1e20 && c == 0) {
            t = ErrorColumn;
            ++err;
        } else if (l == 0 && u >= 1e20 && c > 0) {
            t = LossColumn;
            ++loss;
        } else if (l == 0 && u >= 1e20 && c == 0) {
            t = UpperEnvelope;
            *d.cap = j;
            ++envelope;
        } else if (core < s.k && l > -1e20 && u < 1e20 && u > l) {
            t = core++;
            auto &a = s.cols[t];
            a.slot = j;
            a.s = 1.;
            a.lo = l / a.s;
            a.hi = u / a.s;
            a.g = c * a.s;
            const double margin = .1 * (a.hi - a.lo);
            a.x = fmin(a.hi - margin, fmax(a.lo + margin, 0.));
            a.l = a.r = 1.;
        } else {
            s.stats->fail = 2;
            return;
        }
        d.bind[j] = {t, -1, -1, -1, -1, -1};
    }
    if (core != s.k || loss != s.m || err != s.m || envelope != 1) s.stats->fail = 3;
}

__global__ void identify(State s, Input d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d.m) return;
    int a = d.ptr[i], b = d.ptr[i + 1];
    if (b - a == s.k + 1 && d.al[i] == d.au[i] && fabs(d.al[i]) < 1e20) {
        int err = -1;
        for (int e = a; e < b; ++e) {
            int j = d.idx[e], f = d.bind[j].field;
            if (f >= 0 && isfinite(d.val[e]) && d.val[e] != 0) continue;
            if (f != ErrorColumn || err != -1 || d.val[e] != 1.) {
                atomicExch(&s.stats->fail, 11);
                return;
            }
            err = j;
        }
        if (err < 0 || atomicCAS(&d.bind[err].eq, -1, i) != -1) atomicExch(&s.stats->fail, 12);
        return;
    }
    if (b - a != 2 || d.al[i] != 0 || !(d.au[i] >= 1e20)) {
        atomicExch(&s.stats->fail, 13);
        return;
    }
    int t = d.bind[d.idx[a]].field == LossColumn ? a : a + 1;
    int e = t == a ? a + 1 : a, loss = d.idx[t], other = d.idx[e];
    Binding &v = d.bind[other];
    if (d.bind[loss].field != LossColumn) {
        atomicExch(&s.stats->fail, 14);
        return;
    }
    if (v.field == UpperEnvelope && d.val[e] == 1 && d.val[t] == -1) {
        if (atomicCAS(&d.bind[loss].cap, -1, i) != -1) atomicExch(&s.stats->fail, 15);
    } else if (v.field == ErrorColumn && fabs(d.val[e]) == 1 && d.val[t] == 1) {
        int *side = d.val[e] > 0 ? &v.plus : &v.minus;
        if (atomicCAS(side, -1, i) != -1) atomicExch(&s.stats->fail, 16);
        int owner = atomicCAS(&d.bind[loss].owner, -1, other);
        if (owner != -1 && owner != other) atomicExch(&s.stats->fail, 17);
    } else
        atomicExch(&s.stats->fail, 18);
}

__global__ void order_rows(State s, Input d) {
    if (blockIdx.x || threadIdx.x) return;
    int count = 0;
    for (int j = 0; j < d.n; ++j) {
        const auto &v = d.bind[j];
        if (v.field == LossColumn && (v.cap < 0 || v.owner < 0)) {
            s.stats->fail = 19;
            return;
        }
        if (v.field != ErrorColumn) continue;
        if (v.eq < 0 || v.plus < 0 || v.minus < 0 || count >= s.m) {
            s.stats->fail = 20;
            return;
        }
        int p = d.ptr[v.plus], t = d.idx[p] == j ? d.idx[p + 1] : d.idx[p];
        int q = d.ptr[v.minus], u = d.idx[q] == j ? d.idx[q + 1] : d.idx[q];
        if (t != u || d.bind[t].owner != j) {
            s.stats->fail = 21;
            return;
        }
        Row r{};
        r.eq = v.eq;
        r.plus = v.plus;
        r.minus = v.minus;
        r.loss = t;
        r.error = j;
        r.price = d.cost[t];
        s.rows[count++] = r;
    }
    if (count != s.m) s.stats->fail = 22;
}

__global__ void assemble(State s, Input d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m) return;
    Row &r = s.rows[i];
    r.h = 1.;
    for (int e = d.ptr[r.eq]; e < d.ptr[r.eq + 1]; ++e) {
        int j = d.bind[d.idx[e]].field;
        if (j < 0) continue;
        const double v = d.val[e] * s.cols[j].s;
        s.B[i + j * s.m] = v;
    }
    r.w = 2 * r.price * r.h;
    if (!(r.w > 0 && isfinite(r.w))) {
        atomicExch(&s.stats->fail, 23);
        return;
    }
    r.f = d.al[r.eq];
    s.bz[i] = r.f;
    for (int j = 0; j < s.k; ++j) {
        double &v = s.B[i + s.m * j];
        v /= r.h;
        if (!(v != 0 && isfinite(v))) {
            atomicExch(&s.stats->fail, 24);
            return;
        }
    }
    atomicMax(reinterpret_cast<unsigned long long *>(&s.stats->scale),
              static_cast<unsigned long long>(__double_as_longlong(r.w)));
}

__global__ void recover_core(State s, Input d, double *x, double *z) {
    int j = threadIdx.x;
    if (j >= s.k) return;
    auto &v = s.cols[j];
    x[v.slot] = fmax(d.lo[v.slot], fmin(d.hi[v.slot], v.s * v.x));
    z[v.slot] = (v.l - v.r) * s.stats->scale / v.s;
}

__global__ void recover(State s, Input d, double *x, double *y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.m) return;
    const auto &r = s.rows[i];
    // Compensate the raw subtraction even if the observed deviation is tiny.
    double a = d.al[r.eq], err = 0;
    for (int e = d.ptr[r.eq]; e < d.ptr[r.eq + 1]; ++e) {
        int j = d.idx[e];
        if (j == r.error) continue;
        double coeff = -d.val[e], v = x[j], p = __dmul_rn(coeff, v);
        double sum = __dadd_rn(a, p), part = __dsub_rn(sum, a);
        err += fma(coeff, v, -p) + ((a - (sum - part)) + (p - part));
        a = sum;
    }
    const double delta = a + err;
    x[r.error] = delta;
    x[r.loss] = fabs(delta);
    atomicMax(reinterpret_cast<unsigned long long *>(x + *d.cap),
              static_cast<unsigned long long>(__double_as_longlong(1. + fabs(delta))));
    y[r.eq] = r.price * (r.o - r.p);
    y[r.plus] = r.price * r.p;
    y[r.minus] = r.price * r.o;
}
} // namespace ihpr_lad
