#pragma once
#include "distribution.cuh"
#include <cublas_v2.h>

namespace ihpr_star::branching {
namespace fitting {
// Recompute curvature in the free orthant after every projected step.
constexpr int history = 12, columns = 1 + 2 * history;

struct Store {
    double *base, *grad, *pairs, *matrix, *gram, *weights, *direction, *slope;
    int n;
};

__global__ void free_pairs(Store w, Dp x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n) return;
    double g = w.grad[i] = x.grad[i], p = w.base[i] = x.price[i];
    bool free = (p > 0. || g < 0.) && (p < 25. || g > 0.);
    w.matrix[i] = free ? g : 0.;
    for (int j = 0; j < 2 * count; j++)
        w.matrix[(j + 1) * w.n + i] = free ? w.pairs[j * w.n + i] : 0.;
}

__device__ inline double dot(const double *a, const double *b, int n) {
    double r = 0.;
    for (int i = 0; i < n; i++)
        r += a[i] * b[i];
    return r;
}

// Run the two loops in a basis of at most 25 columns. Skip a new
// curvature pair if the change of active set made it nonpositive.
__global__ void coefficients(Store w, int count, int cursor, double prior) {
    double r[columns]{}, alpha[history]{};
    bool use[history]{};
    int n = 1 + 2 * count;
    r[0] = 1.;
    double gamma = prior;
    bool found = false;
    for (int j = 0; j < count; j++) {
        int k = (cursor + history - 1 - j) % history, a = 2 * k + 1, b = a + 1;
        double sy = w.gram[a * n + b], ss = w.gram[a * n + a], yy = w.gram[b * n + b];
        if (sy <= 1.e-20 || sy <= 1.e-6 * sqrt(ss * yy)) continue;
        use[j] = true;
        if (!found) {
            gamma = fmin(5., fmax(prior * .001, sy / yy));
            found = true;
        }
        alpha[j] = dot(w.gram + a * n, r, n) / sy;
        r[b] -= alpha[j];
    }
    for (int j = 0; j < n; j++)
        r[j] *= gamma;
    for (int j = count; j-- > 0;)
        if (use[j]) {
            int k = (cursor + history - 1 - j) % history, a = 2 * k + 1, b = a + 1;
            double beta = dot(w.gram + b * n, r, n) / w.gram[a * n + b];
            r[a] += alpha[j] - beta;
        }
    for (int j = 0; j < n; j++)
        w.weights[j] = -r[j];
}

__global__ void set_step(Store w, int count, double safe) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n) return;
    double y = 0.;
    for (int j = 0; j < 1 + 2 * count; j++)
        y += w.matrix[j * w.n + i] * w.weights[j];
    if (!isfinite(y)) y = -safe * w.grad[i];
    w.direction[i] = y;
}

__global__ void propose(Store w, Dp x, double alpha, double safe) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double dy = 0.;
    if (i < w.n) {
        double d = safe > 0. ? -safe * w.grad[i] : w.direction[i];
        double p = x.price[i] = fmin(25., fmax(0., w.base[i] + alpha * d));
        dy = w.grad[i] * (p - w.base[i]);
    }
    __shared__ double s[nt];
    s[threadIdx.x] = dy;
    __syncthreads();
    for (int k = nt / 2; k; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (!threadIdx.x) w.slope[blockIdx.x] = s[0];
}

// At most 65,536 prices, hence at most 256 block partials.
__global__ void sum_slope(double *partial, int count) {
    __shared__ double s[nt];
    int i = threadIdx.x;
    s[i] = i < count ? partial[i] : 0.;
    __syncthreads();
    for (int k = nt / 2; k; k >>= 1) {
        if (i < k) s[i] += s[i + k];
        __syncthreads();
    }
    if (!i) partial[0] = s[0];
}

__global__ void save_pair(Store w, Dp x, int cursor) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= w.n) return;
    w.pairs[(2 * cursor) * w.n + i] = x.price[i] - w.base[i];
    w.pairs[(2 * cursor + 1) * w.n + i] = x.grad[i] - w.grad[i];
}

struct Replay {
    cudaStream_t s = nullptr;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~Replay() {
        if (exec) cudaGraphExecDestroy(exec);
        if (g) cudaGraphDestroy(g);
        if (s) cudaStreamDestroy(s);
    }

    void build(Distribution &f, const Layout &l, double t) {
        checked(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        checked(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        f.launch<false>(l, t, s);
        checked(cudaStreamEndCapture(s, &g));
        checked(cudaGraphInstantiate(&exec, g, 0));
    }

    bool evaluate(Distribution &f) {
        checked(cudaGraphLaunch(exec, nullptr));
        f.stats = f.stat.get();
        return !f.stats.bad;
    }
};

struct Fit {
    Buffer<double> base, grad, pairs, matrix, gram, weights, direction, slope;
    Store w{};
    cublasHandle_t handle = nullptr;

    ~Fit() {
        if (handle) cublasDestroy(handle);
    }

    bool init(int n) {
        base.allocate(n);
        grad.allocate(n);
        pairs.allocate(n * (columns - 1));
        matrix.allocate(n * columns);
        gram.allocate(columns * columns);
        weights.allocate(columns);
        direction.allocate(n);
        if (blocks(n) > nt) return false;
        slope.allocate(blocks(n));
        w = {base.p, grad.p, pairs.p, matrix.p, gram.p, weights.p, direction.p, slope.p, n};
        return cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS;
    }

    bool optimize(Distribution &f, const Layout &l, double T, int steps) {
        int count = 0, cursor = 0;
        Replay graph;
        graph.build(f, l, T);
        if (!graph.evaluate(f)) return false;

        double one = 1., zero = 0., prior = .5 * T;
        for (int i = 0; i < steps; i++) {
            if (f.stats.projected < 1.e-8) break;
            double current = f.stats.smooth;
            int n = w.n, k = 1 + 2 * count;
            free_pairs<<<blocks(n), nt>>>(w, f.x, count);
            if (cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, k, n, &one, w.matrix, n, w.matrix, n,
                            &zero, w.gram, k) != CUBLAS_STATUS_SUCCESS)
                return false;
            coefficients<<<1, 1>>>(w, count, cursor, prior);
            set_step<<<blocks(n), nt>>>(w, count, prior);
            bool accepted = false;
            for (int retry = 0; retry < 2 && !accepted; retry++) {
                if (retry) {
                    count = 0;
                    cursor = 0;
                }
                double alpha = 1.;
                for (int j = 0; j < 12; j++, alpha *= .5) {
                    propose<<<blocks(n), nt>>>(w, f.x, alpha, retry ? prior : 0.);
                    sum_slope<<<1, nt>>>(w.slope, blocks(n));
                    double dy = slope.get();
                    if (!std::isfinite(dy) || dy >= 0.) break;

                    if (!graph.evaluate(f)) return false;
                    if (f.stats.smooth >= current - .0001 * dy - 1.e-11) {
                        accepted = true;
                        break;
                    }
                }
            }
            if (!accepted) return false;
            save_pair<<<blocks(n), nt>>>(w, f.x, cursor);
            cursor = (cursor + 1) % history;
            count = std::min(history, count + 1);
        }
        // At the accepted prices, restore the exact hard minimum for
        // the global pricing oracle, with the full conservation audit.

        return f.evaluate(l, T);
    }
};
} // namespace fitting
} // namespace ihpr_star::branching
