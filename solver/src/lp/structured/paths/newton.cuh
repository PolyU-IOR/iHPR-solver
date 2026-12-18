// Projected Newton in resource coordinates for separable path distributions.
// The working graph borrows the uploaded problem. No input array is modified.
#pragma once
#include "entropy.cuh"
#include <cusolverDn.h>

namespace ihpr_path {
namespace master {
using namespace thermal;
constexpr int max_price = 512;
constexpr int max_side = 512;
constexpr double damping = 1.e-8;

struct Box {
    double low, high;
    int below, above;
};

struct Marginal {
    double value, lower, variance;
};

struct Model {
    int r;
    int *old, *index;
    Box *box;
    Marginal *term;
    double *side;
};

struct Status {
    double merit, bound, peak, grad, primal, rp2, scale2, dec, derivative, bb;
    int code, free, updates;
};

struct Vector {
    double *mu, *save, *g, *dx, *slope, *tangent, *temp, *grad0;
    int *allowed, *ids;
    Status *res;
};

__global__ void project_boxes(Graph g, Model b) {
    int q = threadIdx.x + blockIdx.x * blockDim.x;
    if (q >= g.count->aux) return;
    int j = g.side[q], r = g.count->resources;
    Box h{0., g.hi[j], -1, -1};
    bool dominated = g.c[j] >= 0.;
    for (int t = 0; t < r; t++) {
        auto e = g.spec[t];
        double a = b.side[t + r * q] / g.hi[j];
        if (!isfinite(a)) {
            fail(g, 40);
            return;
        }
        if (g.M.rowPtr[e.row + 1] - g.M.rowPtr[e.row] == 1) {
            if (a > 0. && e.rhs / a < h.high) {
                h.high = e.rhs / a;
                h.above = t;
            }
            if (a < 0. && e.rhs / a > h.low) {
                h.low = e.rhs / a;
                h.below = t;
            }
        } else if (a < 0.)
            dominated = false;
    }
    if (h.low > h.high || !isfinite(h.low) || !isfinite(h.high)) fail(g, 41);
    if (dominated && h.low == 0.) h.high = 0.;
    b.box[q] = h;
}

__device__ inline double sumblock(double z, double *a) {
    z = sum32(z);
    int tid = threadIdx.x;
    if (!(tid & 31)) a[tid >> 5] = z;
    __syncthreads();
    z = sum32((tid & 31) < block / 32 ? a[tid & 31] : 0.);
    __syncthreads();
    return z;
}

__global__ void select_rows(Graph g, Model b) {
    int id = blockIdx.x;
    auto e = g.spec[id];
    int i = e.row, t = threadIdx.x, l = g.M.rowPtr[i], u = g.M.rowPtr[i + 1];
    if (u - l == 1 && g.tail[g.M.colIndex[l]] < 0 && g.M.value[l] != 0.) {
        if (!t) b.index[id] = 0;
        return;
    }
    double positive = 0., base = 0.;
    for (int p = l + t; p < u; p += block) {
        int j = g.M.colIndex[p];
        double a = e.sign * g.M.value[p];
        bool side = g.tail[j] < 0;
        positive += (a > 0. && (!side || b.box[g.map[j]].high > 0.));
        if (side) base += a * b.box[g.map[j]].low;
    }
    __shared__ double tmp[block / 32];
    positive = sumblock(positive, tmp);
    base = sumblock(base, tmp);
    if (!t) b.index[id] = (positive > 0. || base > e.rhs * e.scale);
}

__global__ void compact(Graph g, Model b, int *n) {
    int count = 0;
    for (int t = 0; t < g.count->resources; t++) {
        if (b.index[t]) {
            b.index[t] = count;
            b.old[count++] = t;
        } else
            b.index[t] = -1;
    }
    *n = count;
}

__global__ void compact_arcs(Graph g, Model b) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= g.n) return;
    Links &c = g.links[j];
    int k = 0;
    for (int t = 0; t < c.size; t++) {
        int id = b.index[c.id[t]];
        if (id < 0) continue;
        c.id[k] = id;
        c.a[k++] = c.a[t];
    }
    c.size = k;
}

__global__ void initialize(Graph g, Vector v) {
    if (!threadIdx.x && !blockIdx.x) v.res->peak = -CUDART_INF;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double b = 0.;
    if (i < g.m) b = fmax(isfinite(g.b[i]) ? fabs(g.b[i]) : 0., isfinite(g.h[i]) ? fabs(g.h[i]) : 0.);
    b = sum32(b * b);
    if (!(threadIdx.x & 31)) atomicAdd(&v.res->scale2, b);
}

__global__ void standalone(Graph g, Model b, Layer a, Vector v, double T) {
    int q = blockIdx.x;
    int j = g.side[q], r = g.count->resources;
    Box h = b.box[q];
    int t = threadIdx.x;
    double part = 0.;
    for (int k = t; k < b.r; k += block)
        part += b.side[b.old[k] + r * q] * v.mu[k];
    __shared__ double tmp[block / 32];
    part = sumblock(part, tmp);
    if (!t) {
        double w = g.c[j] + part / g.hi[j], width = h.high - h.low, z = w * width;
        double t = z / T, neg = exp(-fabs(t)), den = 1. + neg, p = (t < 0. ? 1. : neg) / den;
        double d = neg / (den * den), l = w * h.low + fmin(z, 0.);
        b.term[q] = {l - T * log1p(neg), l, d * width * width};
        a.flow[j] = h.low + width * p;
        a.press[j] = width * t * d;
        if (!isfinite(t) || !isfinite(l)) fail(g, 42);
    }
}

// Independent resource sums. A few long rows can cover most of the
// matrix, so distribute each across blocks and reduce in a fixed order.
constexpr int stripes = 32;

__global__ void partial_gradient(Graph g, Model b, Layer a, double2 *out) {
    int i = blockIdx.x / stripes, part = blockIdx.x % stripes, k = threadIdx.x;
    int row = g.spec[b.old[i]].row;
    double act = 0., t = 0.;
    for (long long p = (long long)g.M.rowPtr[row] + part * block + k; p < g.M.rowPtr[row + 1];
         p += block * stripes) {
        int j = g.M.colIndex[p];
        double h = g.M.value[p];
        act += h * a.flow[j];
        t += h * a.press[j];
    }
    __shared__ double tmp[block / 32];
    act = sumblock(act, tmp);
    t = sumblock(t, tmp);
    if (!k) out[blockIdx.x] = make_double2(act, t);
}

__global__ void finish_gradient(Graph g, Model b, const double2 *in, Vector v) {
    int i = blockIdx.x, k = threadIdx.x;
    double2 q = in[i * stripes + k];
    auto e = g.spec[b.old[i]];
    double act = sum32(q.x), t = sum32(q.y);
    if (!k) {
        v.g[i] = e.rhs - e.sign * act / e.scale;
        v.slope[i] = e.sign * t / e.scale;
    }
}

__global__ void statistics(Graph g, State s, Layer a, Model b, Vector v, double T) {
    // Only O(resources + boxes + sources). Deterministic order for the merit.
    double f = 0., h = 0., pg = 0., err = 0.;
    for (int k = 0; k < g.count->supply; k++) {
        int j = g.count->initial[k], u = g.head[j];
        f += s.weight[j] + a.v[u];
        h += s.weight[j] + s.distance[u];
    }
    for (int i = 0; i < g.count->aux; i++) {
        f += b.term[i].value;
        h += b.term[i].lower;
    }
    for (int i = 0; i < b.r; i++) {
        auto e = g.spec[b.old[i]];
        double y = v.mu[i] * e.rhs;
        f -= y;
        h -= y;
        double d = fmin(0., v.g[i]) * e.scale;
        err += d * d;
        pg = fmax(pg, fabs(fmin(v.g[i], v.mu[i] / T)));
        if (!(v.mu[i] >= 0.) || !isfinite(v.g[i]) || !isfinite(v.slope[i])) fail(g, 43);
    }
    auto &q = *v.res;
    if (h > q.peak) {
        q.peak = h;
        for (int i = 0; i < b.r; i++)
            v.save[i] = v.mu[i];
    }
    q.merit = -f;
    q.bound = h;
    q.grad = pg;
    q.rp2 = err;
    q.primal = 0.;
    q.code = g.count->bad;
    if (!isfinite(h) || !isfinite(f) || !isfinite(err)) q.code = 44;
}

__global__ void primal(Graph g, Layer a, Vector v) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    double x = sum32(j < g.n ? g.c[j] * a.flow[j] : 0.);
    if (!(threadIdx.x & 31)) atomicAdd(&v.res->primal, x);
}

__global__ void dense_sides(Graph g, Layer a, Model b) {
    int q = blockIdx.x, t = threadIdx.x, r = b.r;
    int l = g.count->resources;
    int j = g.side[q];
    double width = b.term[q].variance;
    if (!(width > 0.)) return;
    __shared__ double tmp[max_price];
    if (t < r) tmp[t] = b.side[l * q + b.old[t]] / g.hi[j];
    __syncthreads();
    if (t < r && tmp[t] != 0.) {
        double val = tmp[t] * width;
        for (int i = 0; i <= t; i++)
            if (tmp[i] != 0.) atomicAdd(a.C + i * r + t, val * tmp[i]);
    }
}

__global__ void save_point(Model b, Vector v) {
    int t = threadIdx.x;
    if (t < b.r) {
        v.temp[t] = v.mu[t];
        v.grad0[t] = v.g[t];
    }
}

__global__ void warm_step(Model b, Vector v, double T, double alpha) {
    int t = threadIdx.x;
    if (t < b.r) v.mu[t] = fmax(0., v.temp[t] - T * alpha * v.grad0[t]);
}

__global__ void warm_stat(Model b, Vector v, double T) {
    double dir = 0., sq = 0., change = 0.;
    for (int i = 0; i < b.r; i++) {
        double diff = (v.mu[i] - v.temp[i]) / T;
        dir += diff * v.grad0[i];
        sq += diff * diff;
        change += diff * (v.g[i] - v.grad0[i]);
    }
    v.res->derivative = dir * T;
    v.res->bb = fmin(1.e4, fmax(1.e-8, sq / fmax(change, 1.e-24)));
}

__global__ void ray(Model b, Vector v, double T, double ratio, double tangent) {
    int t = threadIdx.x;
    if (t < b.r) v.mu[t] = fmax(0., v.temp[t] + ratio * T * v.dx[t] + tangent * T * v.tangent[t]);
}

// First-order prediction in inverse temperature. Working in the
// original price units preserves the orthant for finite temperature changes.
__global__ void rescale_gradient(Model b, Vector v, double r) {
    int t = threadIdx.x;
    if (t >= b.r) return;
    double old = v.g[t];
    v.g[t] = r * old + (1. - r) * v.slope[t];
    v.slope[t] = old;
}

__global__ void new_face(Model b, Vector v, int mode, bool forecast) {
    for (int i = 0; i < b.r; i++) {
        bool positive = v.mu[i] > 0., test = positive || v.g[i] < -1.e-11;
        // During prediction, slope holds the current gradient. Admit
        // prices exposed by either the current or the forecast residual.
        if (forecast && v.slope[i] < -1.e-11) test = true;
        v.allowed[i] = !test ? -1 : ((!mode || positive) ? 1 : 0);
        v.dx[i] = 0.;
        v.tangent[i] = 0.;
    }
    v.res->updates = 0;
}

__global__ void active_set(Model b, Vector v) {
    int count = 0;
    for (int i = 0; i < b.r; i++)
        if (v.allowed[i] > 0) v.ids[count++] = i;
    v.res->free = count;
}

__device__ inline double covariance(Layer a, int i, int j) {
    return a.C[min(i, j) * a.r + max(i, j)] + (i == j ? damping : 0.);
}

// Each factorization gives the constrained step and a temperature predictor.
__global__ void system_matrix(Layer a, Model b, Vector v, double T, int n, double *L, double *rhs) {
    int q = blockIdx.x, tid = threadIdx.x;
    int i = v.ids[q];
    double y = 0.;
    for (int k = tid; k < n; k += block) {
        if (k >= q) L[q * n + k] = covariance(a, i, v.ids[k]);
    }
    for (int j = tid; j < b.r; j += block)
        if (v.allowed[j] == 0) y += covariance(a, i, j) * (v.mu[j] / T);
    __shared__ double tmp[block / 32];
    y = sumblock(y, tmp);
    if (!tid) {
        rhs[q] = y - v.g[i];
        rhs[q + n] = v.slope[i];
    }
}

__global__ void expand_step(Model b, Vector v, double T, int n, double *rhs, int *info) {
    int t = threadIdx.x;
    if (t < b.r) {
        v.tangent[t] = 0.;
        if (v.allowed[t] <= 0) v.grad0[t] = -v.mu[t] / T;
    }
    if (t < n) {
        v.grad0[v.ids[t]] = rhs[t];
    }
    __syncthreads();
    if (t < n) v.tangent[v.ids[t]] = rhs[t + n];
    if (!t && n > 0 && (info[0] || info[1])) v.res->code = 45;
}

// Blocked indices are tested against the exact lower step -mu/T.
// After a repeated block update a feasible single-index pivot is used.
__global__ void pivot(Layer a, Model b, Vector v, double T, int mode) {
    int i = threadIdx.x;
    __shared__ double ratios[max_price], multipliers[max_price], alpha;
    __shared__ int blockid, release;
    double step = i < b.r ? v.grad0[i] : 0., x = i < b.r ? v.mu[i] / T : 0.;
    bool stop = i < b.r && v.allowed[i] > 0 && x + step < -1.e-11;
    ratios[i] = stop ? (mode ? fmax(0., (x + v.dx[i]) / (v.dx[i] - step)) : 0.) : 2.;
    double grad = 0.;
    if (i < b.r && v.allowed[i] == 0) {
        grad = v.g[i];
        for (int j = 0; j < b.r; j++)
            grad += covariance(a, i, j) * v.grad0[j];
    }
    multipliers[i] = grad;
    __syncthreads();
    if (!i) {
        int u = -1, w = -1;
        double p = 1.5, g = -1.e-10;
        for (int j = 0; j < b.r; j++) {
            if (ratios[j] < p) {
                p = ratios[j];
                u = j;
            }
            if (multipliers[j] < g) {
                g = multipliers[j];
                w = j;
            }
            if (!isfinite(v.grad0[j]) || !isfinite(v.tangent[j]) || !isfinite(multipliers[j]))
                v.res->code = 46;
        }
        blockid = u;
        release = w;
        alpha = fmin(p, 1.);
        v.res->updates = (u >= 0 || w >= 0);
    }
    __syncthreads();
    if (i >= b.r) return;
    if (blockid >= 0) {
        if (mode) v.dx[i] = fmax(-x, v.dx[i] + alpha * (step - v.dx[i]));
        if (mode ? i == blockid : stop) {
            v.allowed[i] = 0;
            v.dx[i] = -x;
        }
    } else {
        if (mode ? i == release : grad < -1.e-10) v.allowed[i] = 1;
        v.dx[i] = fmax(step, -x);
    }
}

__global__ void decrement(Model b, Vector v) {
    double dec = 0.;
    for (int i = 0; i < b.r; i++)
        dec -= v.g[i] * v.dx[i];
    v.res->dec = dec;
    if (!isfinite(dec)) v.res->code = 47;
}

__global__ void lift_price(Graph g, State s, Layer a, Model b, Vector v, double *y, double *z) {
    // The source potential can be set to the largest outgoing priced distance.
    // The source arcs have upper bound one, so any surplus is offset by z.
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < g.m && g.b[i] == g.h[i]) {
        if (i == g.count->src - 1) {
            double pot = -CUDART_INF;
            for (int q = 0; q < g.count->supply; q++) {
                int j = g.count->initial[q];
                pot = fmax(pot, s.weight[j] + s.distance[g.head[j]]);
            }
            y[i] = pot;
        } else
            y[i] = s.distance[i];
    }
    if (i < b.r) {
        auto e = g.spec[b.old[i]];
        y[e.row] = -e.sign * v.save[i] / e.scale;
    }
    if (i < g.count->aux) {
        int j = g.side[i], r = g.count->resources;
        double w = g.c[j];
        for (int k = 0; k < b.r; k++)
            w += b.side[r * i + b.old[k]] / g.hi[j] * v.save[k];
        Box h = b.box[i];
        int tight = (w > 0. && h.low > 0.) ? h.below : ((w < 0. && h.high < g.hi[j]) ? h.above : -1);
        if (tight >= 0) {
            auto e = g.spec[tight];
            int p = g.M.rowPtr[e.row];
            double value = w / g.M.value[p];
            if (value * e.sign > 0. || !isfinite(value)) fail(g, 48);
            y[e.row] = value;
            w = 0.;
        }
        z[j] = w;
    }
}

__global__ void lift_edges(Graph g, State s, Layer a, double *x, const double *y, double *z) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= g.n) return;
    // Occupation is a convex combination of unit paths. Handle ulps of
    // overshoot before validating the complete returned point.
    double z0 = a.flow[i];
    if (!isfinite(z0) || z0 < g.lo[i] - 1.e-12 || z0 > g.hi[i] + 1.e-12) fail(g, 49);
    x[i] = fmax(g.lo[i], fmin(g.hi[i], z0));
    if (g.tail[i] >= 0) z[i] = s.weight[i] - y[g.tail[i]] + y[g.head[i]];
    if (!isfinite(x[i]) || !isfinite(z[i])) fail(g, 49);
}

// Bound the component of a first price correction attributable to a
// nearly deterministic path. The prediction reuses the original covariance.
template <bool restore>
__global__ void local_ridge(Layer a, Model b, Vector v, double T, double radius, int power) {
    int j = threadIdx.x;
    if (j >= b.r) return;
    int k = j * b.r + j;
    if (restore)
        a.C[k] = v.temp[j];
    else {
        v.temp[j] = a.C[k];
        double e = fmin(1., fabs(fmin(v.g[j], v.mu[j] / T)));
        double delta = power == 1 ? e : power == 2 ? e * e : e * e * e;
        a.C[k] += delta / radius;
    }
}

struct PriceNewton {
    Buffer<int> old, index, allowed, ids, nfree, info;
    Buffer<Box> boxes;
    Buffer<Marginal> marg;
    Buffer<Status> res;
    Buffer<double> data, L, B, work;
    Model b{};
    Vector v{};
    Status q{};
    Moment fun;
    Buffer<double2> gradients;
    cusolverDnHandle_t handle = nullptr;
    int workspace = 0, sweeps = 0, matrices = 0, pivots = 0;
    double temperature = 0.;
    PriceNewton() = default;
    PriceNewton(const PriceNewton &) = delete;
    PriceNewton &operator=(const PriceNewton &) = delete;

    ~PriceNewton() {
        if (handle) cusolverDnDestroy(handle);
    }

    static void dense(cusolverStatus_t status) {
        if (status != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("path dense algebra failed");
    }

    void allocate_qp(int r) {
        if (r <= 0 || r > max_price) throw std::runtime_error("price capacity");
        L.allocate(r * r);
        B.allocate(2 * r);
        info.allocate(2);
        data.allocate(8 * r);
        data.fill(8 * r);
        allowed.allocate(r);
        ids.allocate(r);
        res.allocate(1);
        res.fill(1);
        double *a = data.p;
        v = {a,         a + r,     a + 2 * r, a + 3 * r, a + 4 * r, a + 5 * r,
             a + 6 * r, a + 7 * r, allowed.p, ids.p,     res.p};
        dense(cusolverDnCreate(&handle));
        dense(cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, r, L.p, r, &workspace));
        work.allocate(std::max(1, workspace));
    }

    bool prepare(Workspace &w) {
        int l = w.h.resources, n = w.h.aux;
        if (n > max_side || !l || w.h.arc_scale <= 0.) return false;
        old.allocate(l);
        index.allocate(l);
        boxes.allocate(std::max(1, n));
        marg.allocate(std::max(1, n));
        nfree.allocate(1);
        b = {0, old.p, index.p, boxes.p, marg.p, w.D.p};
        if (n) project_boxes<<<blocks(n), block>>>(w.g, b);
        checked(cudaGetLastError());
        if (w.header.get().bad) return false;
        select_rows<<<l, block>>>(w.g, b);
        compact<<<1, 1>>>(w.g, b, nfree.p);
        checked(cudaGetLastError());
        int r = b.r = nfree.get();
        if (r <= 0 || r > max_price) return false;
        compact_arcs<<<blocks(w.g.n), block>>>(w.g, b);
        checked(cudaGetLastError());
        // The graph retains its full device specification for the dual lift.
        w.h.resources = r;
        fun.prepare(w);
        gradients.allocate(stripes * r);
        allocate_qp(r);
        initialize<<<blocks(w.g.m), block>>>(w.g, v);
        checked(cudaGetLastError());
        temperature = std::max(.12 * w.h.arc_scale, .08 * w.h.aux_scale);
        return temperature > 0. && std::isfinite(temperature);
    }

    bool evaluate(Workspace &w, double T, bool objective = false, bool bb = false) {
        sweeps++;
        fun.sweep(w, v.mu, T, objective);
        if (w.h.aux) standalone<<<w.h.aux, block>>>(w.g, b, fun.a, v, T);
        partial_gradient<<<b.r * stripes, block>>>(w.g, b, fun.a, gradients.p);
        finish_gradient<<<b.r, stripes>>>(w.g, b, gradients.p, v);
        statistics<<<1, 1>>>(w.g, w.s, fun.a, b, v, T);
        if (objective) primal<<<blocks(w.g.n), block>>>(w.g, fun.a, v);
        if (bb) warm_stat<<<1, 1>>>(b, v, T);
        checked(cudaGetLastError());
        q = res.get();
        return !q.code && sweeps < 720;
    }

    bool startup(Workspace &w, double T) {
        if (!evaluate(w, T)) return false;
        double step = 1.;
        for (int i = 0; i < 12; i++) {
            save_point<<<1, max_price>>>(b, v);
            double before = q.merit;
            for (int j = 0;; j++) {
                warm_step<<<1, max_price>>>(b, v, T, step);
                if (!evaluate(w, T, false, true)) return false;
                if (q.merit <= before + .02 * q.derivative + 1.e-13 * T) break;
                if (j >= 29) return false;
                step *= .4;
            }
            step = q.bb;
        }
        return true;
    }

    bool direction(Workspace &w, double T) {
        // Request T times the price Hessian, the raw feature covariance.
        fun.hessian(w, 1.);
        if (w.h.aux) dense_sides<<<w.h.aux, max_price>>>(w.g, fun.a, b);
        local_ridge<false><<<1, max_price>>>(fun.a, b, v, T, 10., 2);
        bool good = solve_qp(T);
        local_ridge<true><<<1, max_price>>>(fun.a, b, v, T, 10., 2);
        return good;
    }

    bool solve_qp(double T, bool forecast = false) {
        if (!forecast) matrices++;
        for (int mode = 0; mode < 2; mode++) {
            new_face<<<1, 1>>>(b, v, mode, forecast);
            for (int iter = 0; iter < (mode ? 2 * b.r + 8 : 12); iter++) {
                ihpr_time::Span iteration_time(ihpr_time::Interior);
                pivots++;
                active_set<<<1, 1>>>(b, v);
                checked(cudaGetLastError());
                int n = res.get().free;
                if (n > 0) {
                    system_matrix<<<n, block>>>(fun.a, b, v, T, n, L.p, B.p);
                    checked(cudaGetLastError());
                    dense(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, n, L.p, n, work.p, workspace,
                                           info.p); }));
                    dense(
                        ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(handle, CUBLAS_FILL_MODE_LOWER, n, 2, L.p, n, B.p, n, info.p + 1); },2));
                }
                expand_step<<<1, max_price>>>(b, v, T, n, B.p, info.p);
                pivot<<<1, max_price>>>(fun.a, b, v, T, mode);
                decrement<<<1, 1>>>(b, v);
                checked(cudaGetLastError());
                q = res.get();
                if (q.code || pivots > 1100) return false;
                if (!q.updates) return true;
            }
        }
        return false;
    }

    bool iterate(Workspace &w) {
        double T = temperature;
        if (!startup(w, T)) return false;
        for (int k = 0; k < 36; k++) {
            temperature = T;
            // Each accepted Armijo point already owns its full flow and
            // tangent. An extrapolation changes the temperature and must be
            // evaluated anew. Never consume a rejected trial as an iterate.
            for (int j = 0; j <= 15; j++) {
                if (j == 0 && !evaluate(w, T, true)) return false;
                double gap = std::abs(q.primal - q.peak) / (1. + std::abs(q.primal) + std::abs(q.peak));
                bool primal_ok = std::sqrt(q.rp2) < 1.e-8 * (1. + std::sqrt(q.scale2));
                if (q.grad < 8.e-6 && gap < 2.e-7 && primal_ok) return true;
                if (matrices >= 230 || !direction(w, T)) return false;
                save_point<<<1, max_price>>>(b, v);
                if ((q.dec <= 0.015 && ((q.grad < 8.e-6 && primal_ok) || gap > 1.9e-7)) || j == 15) {
                    if (q.dec > .1 || q.dec < -1.e-6) return false;
                    // Accept a coarser central point for prediction only. The
                    // original primal, dual and gap tests above are unchanged.
                    double ratio = q.dec < 0.015 ? 0.32 : .72;
                    // Change the linear term, reuse the covariance, and
                    // enforce nonnegative prices in the predictor itself.
                    rescale_gradient<<<1, max_price>>>(b, v, ratio);
                    if (!solve_qp(T, true)) return false;
                    ray<<<1, max_price>>>(b, v, T, 1., 0.);
                    T *= ratio;
                    break;
                }
                double alpha = 1., f = q.merit, dec = q.dec;
                for (int ls = 0;; ls++) {
                    ray<<<1, max_price>>>(b, v, T, alpha, 0.);
                    if (!evaluate(w, T, true)) return false;
                    if (q.merit <= f - .01 * alpha * T * dec + 3.e-15 * std::max(1., std::abs(f))) break;
                    if (ls >= 34) return false;
                    alpha *= .5;
                }
            }
        }
        return false;
    }

    bool recover(Workspace &w, double *x, double *y, double *z) {
        checked(cudaMemset(y, 0, sizeof(double) * w.g.m));
        w.recover_distances(v.save);
        lift_price<<<blocks(std::max(w.g.m, w.h.aux)), block>>>(w.g, w.s, fun.a, b, v, y, z);
        lift_edges<<<blocks(w.g.n), block>>>(w.g, w.s, fun.a, x, y, z);
        checked(cudaGetLastError());
        return !w.header.get().bad;
    }
};
} // namespace master
} // namespace ihpr_path
