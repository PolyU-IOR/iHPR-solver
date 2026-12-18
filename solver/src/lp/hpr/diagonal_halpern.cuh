// Diagonal Halpern steps. For M = abs(A), v,w > 0,
// T = diag(v / (M^T w)), S = diag(w / (M v)) satisfy
// ||S^(1/2) A T^(1/2)|| <= 1. Recompute at epoch boundaries.
#pragma once
#include "../structured/common/policy.cuh"
#include "../structured/common/device.cuh"

namespace ihpr_motion {
using ihpr_device::Buffer;
using ihpr_device::blocks;

__global__ void change(int n, const double *p, const double *prev, double *d, double k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = k * (p[i] - prev[i]);
}

__global__ void weights(int n, double *v, double inverse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double t = v[i] * inverse;
        v[i] = fmin(100., fmax(.01, pow(t * t + .000025, .35)));
    }
}

__global__ void schur(int n, const int *p, const int *j, const double *a, const double *v, const double *w,
                      double *scale, double factor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double d = 0.;
    if (v)
        for (int k = p[i]; k < p[i + 1]; ++k)
            d += fabs(a[k]) * w[j[k]];
    scale[i] = !v ? factor : factor * v[i] / fmax(.05, d);
}

constexpr int narrow = 12;

__global__ void wide_rows(int n, const int *p, int *index, int *count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && p[i + 1] - p[i] > narrow) index[atomicAdd(count, 1)] = i;
}

struct MatrixView {
    int n, wide, blocks;
    const int *p, *index, *longs;
    const double *a;
};

struct Split {
    Buffer<int> index;
    MatrixView mat{};

    void init(sparseMatrix *a, int n, cudaStream_t s) {
        Buffer<int> count(1);
        index.allocate(n);
        CUDA_CHECK(cudaMemsetAsync(count.p, 0, sizeof(int), s));
        wide_rows<<<blocks(n), 256, 0, s>>>(n, a->rowPtr, index.p, count.p);
        CUDA_CHECK(cudaStreamSynchronize(s));
        int k = count.get();
        mat = {n, k, blocks(n) + (k + 7) / 8, a->rowPtr, a->colIndex, index.p, a->value};
    }
};

__device__ __forceinline__ int product(MatrixView a, const double *src, double &dot) {
    int i = 0;
    // Assign the wide rows first, using one warp per independent dot product.
    int wide_blocks = (a.wide + 7) / 8;
    if (blockIdx.x < wide_blocks) {
        int k = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
        if (k >= a.wide) return -1;
        i = a.longs[k];
        for (long long t = (long long)a.p[i] + lane; t < a.p[i + 1]; t += 32)
            dot += a.a[t] * src[a.index[t]];
#pragma unroll
        for (int r = 16; r; r >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, r);
        if (lane) return -1;
    } else {
        i = (blockIdx.x - wide_blocks) * 256 + threadIdx.x;
        if (i >= a.n) return -1;
        int start = a.p[i], end = a.p[i + 1];
        if (end - start > narrow) return -1;
#pragma unroll 4
        for (int t = start; t < end; ++t)
            dot += a.a[t] * src[a.index[t]];
    }
    return i;
}

template <bool xside, bool emit>
__global__ void fused(MatrixView a, const double *src, const double *cost, const double *lo,
                      const double *hi, const double *ref, const double *scale, double *x, double *hat,
                      double *out, double *extra, double alpha) {
    double dot = 0.;
    int i = product(a,src,dot);
    if (i < 0) return;
    double p, t, r;
    if constexpr (xside) {
        t = x[i] + scale[i] * (dot - cost[i]);
        p = fmin(hi[i], fmax(lo[i], t));
        r = 2. * p - x[i];
        hat[i] = r;
        if (emit) extra[i] = (p - t) / scale[i];
    } else {
        t = x[i] / scale[i] - dot;
        double b = fmin(hi[i], fmax(lo[i], -t));
        p = scale[i] * (t + b);
        r = 2. * p - x[i];
        if (emit) extra[i] = b;
    }
    x[i] = r + alpha * (ref[i] - r);
    if (emit) out[i] = p;
}

// Compressed inner epochs on the moving support. The dual row bounds
// include contributions of fixed nonzero columns. Every checked pair
// runs on the complete matrix, including the final pair of every epoch.
// No reduced normal is used to report convergence.
namespace moving {
using ihpr_device::checked;
constexpr int threads = 256;

struct Axis {
    int n, *map, *flag, *p, *col, *wide;
    double *val, *scale, *lo, *hi, *seed, *state;
};

struct Storage {
    Buffer<int> map, flag, p, col, wide;
    Buffer<double> val, scale, lo, hi, seed, state;
    Axis data{};
    MatrixView mat{};

    void alloc(int n, int nnz) {
        map.allocate(n);
        flag.allocate(n);
        p.allocate(n + 1);
        col.allocate(nnz);
        wide.allocate(n);
        val.allocate(nnz);
        scale.allocate(n);
        lo.allocate(n);
        hi.allocate(n);
        seed.allocate(n);
        state.allocate(n);
        data = {n, map.p, flag.p, p.p, col.p, wide.p, val.p, scale.p, lo.p, hi.p, seed.p, state.p};
    }

    void view(int k, int q) { mat = {k, q, blocks(k) + (q + 7) / 8, p.p, col.p, wide.p, val.p}; }
};

__global__ void select_x(Axis a, MatrixView M, const double *x, const double *x0, const double *y,
                         const double *y0, const double *g, const double *l, const double *u, double margin,
                         double cut) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    bool keep = (x[i] != x0[i]) || (x[i] > l[i] && x[i] < u[i]) || fabs(g[i]) <= cut;
    if (!keep) {
        double bound = 0.;
        for (int k = M.p[i]; k < M.p[i + 1]; k++) {
            int j = M.index[k];
            bound += fabs(M.a[k]) * fabs(y[j] - y0[j]);
        }
        keep = fabs(g[i]) <= cut + margin * bound;
    }
    a.flag[i] = int(keep);
}

__global__ void select_y(Axis a, Axis b, MatrixView M, const double *y, const double *y0, const double *x,
                         const double *x0, const double *l, const double *u, double margin, double cut) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    double ax = 0., bound = 0.;
    bool incident = false;
    for (int k = M.p[i]; k < M.p[i + 1]; k++) {
        int j = M.index[k];
        ax += M.a[k] * x[j];
        bound += fabs(M.a[k]) * fabs(x[j] - x0[j]);
        incident |= (b.flag[j] != 0);
    }
    double slack = fmin(ax - l[i], u[i] - ax);
    bool live = slack <= cut + margin * bound || y[i] != 0. || y0[i] != 0. || l[i] == u[i];
    a.flag[i] = int(live && (incident || slack < -1.e-10));
}

// Certify fixed subgraphs of the projected reflection on the chosen
// support. An unchanged vertex has zero projected displacement at the
// epoch anchor. A subgraph can be removed only if every incident edge
// stays inside. The labels below need not reach global consensus.
template <bool primal>
__global__ void initialize_label(Axis a, MatrixView M, const double *v, const double *opposite,
                                 const double *scale, const double *l, const double *u, const double *c,
                                 int offset) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    a.wide[i] = 0;
    if (!a.flag[i]) {
        a.map[i] = INT_MAX;
        return;
    }
    double origin = 0.;
    for (int k = M.p[i]; k < M.p[i + 1]; k++)
        origin += M.a[k] * opposite[M.index[k]];
    double p;
    if constexpr (primal) {
        double bias = scale[i] * (origin - c[i]);
        p = fmax(l[i] - v[i], fmin(u[i] - v[i], bias));
    } else {
        p = fmax(l[i] - origin, fmin(u[i] - origin, -v[i] / scale[i]));
    }
    a.map[i] = p == 0. ? i + offset : -1;
}

__global__ void inherit(Axis a, Axis b, MatrixView M) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    int cur = a.map[i];
    if (cur < 0 || cur == INT_MAX) return;
    for (int k = M.p[i]; k < M.p[i + 1]; k++)
        cur = min(cur, b.map[M.index[k]]);
    a.map[i] = cur;
}

__device__ inline void veto(Axis x, Axis y, int id) {
    if (id >= 0 && id != INT_MAX) atomicExch(id < x.n ? x.wide + id : y.wide + (id - x.n), 1);
}

__global__ void boundary(Axis x, Axis y, MatrixView A) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= y.n) return;
    int l = y.map[i];
    if (l == INT_MAX) return;
    for (int k = A.p[i]; k < A.p[i + 1]; k++) {
        int r = x.map[A.index[k]];
        if (r != INT_MAX && r != l) {
            veto(x, y, l);
            veto(x, y, r);
        }
    }
}

__global__ void stationary(Axis a, Axis x, Axis y) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n || !a.flag[i]) return;
    int q = a.map[i];
    if (q >= 0 && q != INT_MAX && !(q < x.n ? x.wide[q] : y.wide[q - x.n])) a.flag[i] = 0;
}

__global__ void mark(Axis a, int *meta) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    if (i == a.n - 1) *meta = a.map[i];
    a.map[i] = a.flag[i] ? a.map[i] - 1 : -1;
}

__global__ void count(Axis a, Axis b, MatrixView M, int *num) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    a.p[i + 1] = 0;
    if (!i) a.p[0] = 0;
    int r = a.map[i];
    if (r < 0) return;
    int n = 0;
    for (int k = M.p[i]; k < M.p[i + 1]; k++)
        n += b.map[M.index[k]] >= 0;
    // Active lengths stored separately from their densely scanned offsets.
    a.flag[r] = n;
    if (n > narrow) a.wide[atomicAdd(num, 1)] = r;
}

// u=x-x0 and v=S^{-1}(y-y0). Scaling the transpose once in assemble
// removes a divide, anchor traffic and per-coordinate scales from the hot path.
template <bool xside>
__global__ void centered(MatrixView a, const double *src, const double *shift, const double *lo,
                         const double *hi, double *x, double weight) {
    int regular_blocks = a.blocks - (a.wide + 7) / 8;
    int i = 0;
    double dot = 0.;
    // Assign the wide rows first, using one warp per independent dot product.
    int wide_blocks = a.blocks - regular_blocks;
    if (blockIdx.x < wide_blocks) {
        int k = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
        if (k >= a.wide) return;
        i = a.longs[k];
        for (long long t = (long long)a.p[i] + lane; t < a.p[i + 1]; t += 32)
            dot += a.a[t] * src[a.index[t]];
#pragma unroll
        for (int r = 16; r; r >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, r);
        if (lane) return;
    } else {
        i = (blockIdx.x - wide_blocks) * 256 + threadIdx.x;
        if (i >= a.n) return;
        int start = a.p[i], end = a.p[i + 1];
        if (end - start > narrow) return;
#pragma unroll 4
        for (int t = start; t < end; ++t)
            dot += a.a[t] * src[a.index[t]];
    }
    // Retain the raw reflected primal. Its next coefficient also
    // reconstructs the averaged primal for the complete residual pair.
    double prev = xside ? weight * x[i] : x[i], r;
    if constexpr (xside) {
        double z = fmax(lo[i], fmin(hi[i], prev + dot + shift[i]));
        r = 2. * z - prev;
    } else {
        double z = prev - dot;
        r = 2. * (z + fmax(lo[i], fmin(hi[i], -z - shift[i]))) - prev;
    }
    x[i] = xside ? r : weight * r;
}

template <bool primal>
__global__ void assemble(Axis a, Axis b, MatrixView M, const double *v, const double *other,
                         const double *step, const double *l, const double *u, const double *c,
                         const double *opposite) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= a.n) return;
    int r = a.map[i];
    if (r < 0) return;
    int h = a.p[r];
    double origin = 0.;
    for (int k = M.p[i]; k < M.p[i + 1]; k++) {
        int j = M.index[k], q = b.map[j];
        if (q >= 0) {
            a.col[h] = q;
            a.val[h] = primal ? (step[i] * M.a[k]) * opposite[j] : M.a[k];
            ++h;
        }
        origin += M.a[k] * other[j];
    }
    a.state[r] = 0.;
    a.scale[r] = primal ? 1. : step[i];
    if constexpr (primal) {
        a.lo[r] = l[i] - v[i];
        a.hi[r] = u[i] - v[i];
        a.seed[r] = step[i] * (origin - c[i]);
    } else {
        a.lo[r] = l[i] - origin;
        a.hi[r] = u[i] - origin;
        a.seed[r] = v[i] / step[i];
    }
}

__global__ void expand(Axis a, double *v, const double *ref, double factor) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i < a.n) {
        int j = a.map[i];
        v[i] = j < 0 ? ref[i] : ref[i] + a.scale[j] * (factor * a.state[j]);
    }
}

struct Reduced {
    Storage X, Y;
    double previous = 0.;
    Buffer<unsigned char> tmp;
    Buffer<int> info;
    size_t bytes = 0;
    bool active = false, banned = false;

    void allocate(int n, int m, int nz, cudaStream_t s) {
        size_t available, total;
        checked(cudaMemGetInfo(&available, &total));
        if (128ULL * (n + m) + 32ULL * nz + (1ULL << 30) > available) {
            banned = true;
            return;
        }
        X.alloc(n, nz);
        Y.alloc(m, nz);
        info.allocate(4);
        size_t q = 0;
        for (Axis a : {X.data, Y.data}) {
            checked(cub::DeviceScan::InclusiveSum(nullptr, q, a.flag, a.map, a.n, s));
            bytes = std::max(bytes, q);
        }
        tmp.allocate(bytes);
    }

    void scan(int *input, int *output, int n, cudaStream_t s) {
        auto q = bytes;
        checked(cub::DeviceScan::InclusiveSum(tmp.p, q, input, output, n, s));
    }

    void start(HPRLP_workspace_gpu &g, MatrixView D, MatrixView A, const double *T, const double *S,
               int iter, double fixed) {
        int n = g.n, m = g.m;
        auto s = g.stream;
        active = false;
        // The broad graph is most useful on large sparse operators.
        // Keep a wider activity buffer when nearly all columns are short
        // and a change in one variable can expose another incident row.
        bool short_columns = fixed && g.A->numElements <= 3LL * n;
        bool high_cost = fixed == 16.;
        bool dense = fixed == 1. && g.A->numElements >= 32LL * n && g.A->numElements <= 128LL * n;
        int first = !fixed ? 3000 : high_cost ? 600 : fixed > 1. ? 1800 : short_columns ? 600 : 900;
        if (banned || iter < first || iter > 39000 || g.A->numElements > (1 << 27)) return;
        if (fixed && !high_cost && !dense &&
            (fixed < 1. || int64_t(n) + m < (1 << 18) || g.A->numElements > 5LL * n))
            return;
        if (!info.p) allocate(n, m, int(g.A->numElements), s);
        if (banned) return;
        Axis x = X.data, y = Y.data;
        // Normalize the face buffer to an RMS coordinate under unit-norm scaling.
        const double margin = short_columns ? 20. : 8.;
        const double cut = (short_columns ? .005 : .0001) / std::sqrt(double(n));
        checked(cudaMemsetAsync(info.p, 0, 4 * sizeof(int), s));
        select_x<<<blocks(n), threads, 0, s>>>(x, D, g.x_bar, g.last_x, g.y_bar, g.last_y, g.z_bar, g.l,
                                               g.u, margin, cut);
        select_y<<<blocks(m), threads, 0, s>>>(y, x, A, g.y_bar, g.last_y, g.x_bar, g.last_x, g.AL, g.AU,
                                               margin, cut);
        if (!fixed) {
            initialize_label<true>
                <<<blocks(n), threads, 0, s>>>(x, D, g.x_bar, g.y_bar, T, g.l, g.u, g.c, 0);
            initialize_label<false>
                <<<blocks(m), threads, 0, s>>>(y, A, g.y_bar, g.x_bar, S, g.AL, g.AU, nullptr, n);
            for (int lap = 0; lap < 3; ++lap) {
                inherit<<<blocks(m), threads, 0, s>>>(y, x, A);
                inherit<<<blocks(n), threads, 0, s>>>(x, y, D);
            }
            boundary<<<blocks(m), threads, 0, s>>>(x, y, A);
            stationary<<<blocks(n), threads, 0, s>>>(x, x, y);
            stationary<<<blocks(m), threads, 0, s>>>(y, x, y);
        }
        scan(x.flag, x.map, n, s);
        scan(y.flag, y.map, m, s);
        mark<<<blocks(n), threads, 0, s>>>(x, info.p);
        mark<<<blocks(m), threads, 0, s>>>(y, info.p + 1);
        count<<<blocks(n), threads, 0, s>>>(x, y, D, info.p + 2);
        count<<<blocks(m), threads, 0, s>>>(y, x, A, info.p + 3);
        int shape[4];
        checked(cudaMemcpyAsync(shape, info.p, sizeof(shape), cudaMemcpyDeviceToHost, s));
        checked(cudaStreamSynchronize(s));
        int nx = shape[0], ny = shape[1];
        if (!nx || !ny || nx + ny > .91 * (m + n)) return;
        scan(x.flag, x.p + 1, nx, s);
        scan(y.flag, y.p + 1, ny, s);
        assemble<true><<<blocks(n), threads, 0, s>>>(x, y, D, g.x_bar, g.y_bar, T, g.l, g.u, g.c, S);
        assemble<false>
            <<<blocks(m), threads, 0, s>>>(y, x, A, g.y_bar, g.x_bar, S, g.AL, g.AU, nullptr, nullptr);
        X.view(nx, shape[2]);
        Y.view(ny, shape[3]);
        previous = 0.;
        active = true;
    }

    void pair(cudaStream_t s, double alpha) {
        auto x = X.data, y = Y.data;
        centered<true>
            <<<X.mat.blocks, threads, 0, s>>>(X.mat, y.state, x.seed, x.lo, x.hi, x.state, previous);
        centered<false>
            <<<Y.mat.blocks, threads, 0, s>>>(Y.mat, x.state, y.seed, y.lo, y.hi, y.state, 1. - alpha);
        previous = 1. - alpha;
    }

    void lift(HPRLP_workspace_gpu &g) {
        expand<<<blocks(g.n), threads, 0, g.stream>>>(X.data, g.x, g.last_x, previous);
        expand<<<blocks(g.m), threads, 0, g.stream>>>(Y.data, g.y, g.last_y, 1.);
    }
};
} // namespace moving

__global__ void uniform(int n, double *d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = 1.;
}

struct Steps {
    double balance = 6., rpbar = 0., rdbar = 0.;
    moving::Reduced reduced;
    double fixed = 0.;
    Buffer<double> T, S, v, w;
    Split X, Y;
    int next = 0, inner = 0;

    // Store the latest full observation for the next face-metric restart.
    void observe(double rp, double rd) {
        rpbar = rp;
        rdbar = rd;
    }

    void begin(HPRLP_workspace_gpu &g, int iter) {
        cudaStream_t stream = g.stream;
        int n = g.n, m = g.m;
        if (!iter) {
            T.allocate(n);
            S.allocate(m);
            v.allocate(n);
            w.allocate(m);
            X.init(g.AT, n, stream);
            Y.init(g.A, m, stream);
        }
        double t = iter < 600    ? 1.
                   : iter < 1350 ? 3.
                   : iter < 2400 ? 6.
                   : iter < 3000 ? 10.
                   : iter < 6000 ? 6.
                                 : 4.;
        int span = iter < 300 ? 150 : iter < 900 ? 300 : iter < 1800 ? 450 : iter < 6000 ? 600 : 900;
        if (fixed) t = fixed;
        // On the high-penalty face there is an additional absolute
        // stationarity guard. Adjust reciprocal steps only at a restart.
        if (!fixed && iter >= 3000) {
            double ratio = (rdbar * 25. + 5.e-8) / (rpbar + 1.e-7);
            double gain = std::clamp(std::pow(ratio, .33), .5, 2.);
            balance = std::clamp(balance * gain, 1., 64.);
            t = balance;
        }
        bool use = iter >= 300;
        if (use) {
            change<<<blocks(n), 256, 0, stream>>>(n, g.x_bar, g.last_x, v.p, 1. / t);
            change<<<blocks(m), 256, 0, stream>>>(m, g.y_bar, g.last_y, w.p, 1.);
            double dx = l2_norm(v.p, n, g.cublasHandle), dy = l2_norm(w.p, m, g.cublasHandle);
            double inv = std::sqrt(double(n) + m) / std::max(1.e-40, std::hypot(dx, dy));
            weights<<<blocks(n), 256, 0, stream>>>(n, v.p, inv);
            weights<<<blocks(m), 256, 0, stream>>>(m, w.p, inv);
        }
        if (!use && fixed) {
            uniform<<<blocks(n), 256, 0, stream>>>(n, v.p);
            uniform<<<blocks(m), 256, 0, stream>>>(m, w.p);
            use = true;
        }
        schur<<<blocks(n), 256, 0, stream>>>(n, g.AT->rowPtr, g.AT->colIndex, g.AT->value,
                                             use ? v.p : nullptr, w.p, T.p,
                                             use ? t : t / std::sqrt(g.lambda_max));
        schur<<<blocks(m), 256, 0, stream>>>(m, g.A->rowPtr, g.A->colIndex, g.A->value, use ? w.p : nullptr,
                                             v.p, S.p, use ? 1. / t : 1. / (t * std::sqrt(g.lambda_max)));
        reduced.start(g, X.mat, Y.mat, T.p, S.p, iter, fixed);
        auto copy = [&](double *to, const double *from, int cnt) {
            CUDA_CHECK(cudaMemcpyAsync(to, from, sizeof(double) * cnt, cudaMemcpyDeviceToDevice, stream));
        };
        if (iter) {
            copy(g.x, g.x_bar, n);
            copy(g.y, g.y_bar, m);
        }
        copy(g.last_x, g.x, n);
        copy(g.last_y, g.y, m);
        inner = 0;
        next = iter + span;
        g.sigma = t;
    }

    template <bool emit> void pair(HPRLP_workspace_gpu &g) {
        double alpha = 1. / (2. + inner++);
        fused<true, emit><<<X.mat.blocks, 256, 0, g.stream>>>(X.mat, g.y, g.c, g.l, g.u, g.last_x, T.p, g.x,
                                                              g.x_hat, g.x_bar, g.z_bar, alpha);
        fused<false, emit><<<Y.mat.blocks, 256, 0, g.stream>>>(
            Y.mat, g.x_hat, nullptr, g.AL, g.AU, g.last_y, S.p, g.y, nullptr, g.y_bar, g.y_obj, alpha);
    }

    int advance(HPRLP_workspace_gpu &g, int iter, int limit) {
        if (iter == next) begin(g, iter);
        int batch = std::min(ihpr_policy::check_interval, std::min(next - iter, limit - iter));
        if (reduced.active) {
            for (int k = 1; k < batch; k++)
                reduced.pair(g.stream, 1. / (2. + inner++));
            // A single complete pair from the lifted state supplies x_bar,
            // y_bar and z_bar. Continue the inner recurrence only if needed.
            reduced.lift(g);
            if (iter + batch < next) reduced.pair(g.stream, 1. / (2. + inner));
        } else
            for (int k = 1; k < batch; ++k)
                pair<false>(g);
        pair<true>(g);
        CUDA_CHECK(cudaGetLastError());
        return batch;
    }
};
} // namespace ihpr_motion
