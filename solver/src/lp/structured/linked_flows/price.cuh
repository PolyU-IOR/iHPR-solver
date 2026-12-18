#pragma once
#include "matrix.cuh"
#include <cstring>

namespace ihpr_transit::pricing {
using namespace ihpr_transit::matrix;

struct State {
    double *x, *y, *xa, *ya, *ip, *id, *p, *d, *u;
    int *counter;
};

struct Metrics {
    unsigned long long pr, du;
    int bad, rx, ry, posx, posy;
    double left, right;
};

__device__ inline void maximum(unsigned long long *p, double v) {
    atomicMax(p, (unsigned long long)__double_as_longlong(fmax(v, 0.)));
}

__global__ void ones(Operator a, State s) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.n) s.x[i] = 1.;
    if (i < a.m) s.y[i] = 1.;
}

__global__ void initialize(Operator a, State s, double scale, Metrics *out) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.n) {
        if (!(s.ip[i] > 0.)) atomicExch(&out->bad, 1);
        s.ip[i] = scale / fmax(1., s.ip[i]);
        s.xa[i] = s.x[i] = 0.;
    }
    if (i < a.m) {
        if (!(s.id[i] > 0.)) atomicExch(&out->bad, 2);
        s.id[i] = 1. / (scale * fmax(1., s.id[i]));
        s.ya[i] = s.y[i] = 0.;
    }
}

constexpr int interval = 400, chunk = 20;

__device__ inline double anchored(int tick, double v, double &anchor, double reflected) {
    if (tick == interval) {
        anchor = v;
        return v;
    }
    return (anchor + double(tick) * reflected) / (tick + 1.);
}

__global__ void path_step(Operator a, State s, int index) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= a.n) return;
    double v = combine(a, i, s.y, s.u);
    if (!(threadIdx.x & 31)) {
        double x = s.x[i], z = fmax(0., x + s.ip[i] * (a.c[i] - v));
        s.p[i] = 2. * z - x;
        s.x[i] = anchored(*s.counter + index, z, s.xa[i], s.p[i]);
    }
}

__global__ void price_step(Operator a, State s, int index) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= a.m) return;
    double v = i < a.d ? s.d[i] : prod<false>(a.w, i - a.d, s.u);
    if (!(threadIdx.x & 31)) {
        double y = s.y[i], z = y + s.id[i] * (v - 1.);
        if (!a.free_row(i)) z = fmax(0., z);
        s.y[i] = anchored(*s.counter + index, z, s.ya[i], 2. * z - y);
    }
}

__global__ void advance(int *k) {
    *k = (*k + chunk) % interval;
}

__global__ void measure(Operator a, State s, Metrics *h, double win, double band) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < a.n) {
        double x = s.x[i], z = a.c[i] - s.p[i];
        if (x < 0. || !isfinite(x) || !isfinite(z)) atomicExch(&h->bad, 3);
        maximum(&h->du, z);
        if (x > 0.) atomicAdd(&h->posx, 1);
        if (x > 0. || z >= -win) atomicAdd(&h->rx, 1);
        atomicAdd(&h->left, x * a.c[i]);
    }
    if (i < a.m) {
        double y = s.y[i], v = s.d[i] - 1.;
        bool eq = a.free_row(i);
        if ((!eq && y < 0.) || !isfinite(y) || !isfinite(v)) atomicExch(&h->bad, 4);
        maximum(&h->pr, eq ? fabs(v) : v);
        if (!eq && y > 0.) atomicAdd(&h->posy, 1);
        if (y > 0. || v >= -band || eq) atomicAdd(&h->ry, 1);
        atomicAdd(&h->right, y);
    }
}

struct Capture {
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    ~Capture() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
    }

    void run(Operator a, State s, int steps) {
        checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int j = 1; j <= chunk; j++) {
            apply<false><<<blocks(32 * a.r), nt, 0, stream>>>(a.wt, s.y + a.d, s.u);
            path_step<<<blocks(32 * a.n), nt, 0, stream>>>(a, s, j);
            forward_p<<<blocks(32 * a.p.m), nt, 0, stream>>>(a, s.p, s.d, s.u);
            price_step<<<blocks(32 * a.m), nt, 0, stream>>>(a, s, j);
        }
        advance<<<1, 1, 0, stream>>>(s.counter);
        checked(cudaStreamEndCapture(stream, &graph));
        checked(cudaGraphInstantiate(&exec, graph, 0));
        for (int i = 0; i < steps; i += chunk)
            checked(cudaGraphLaunch(exec, stream));
        checked(cudaStreamSynchronize(stream));
    }
};

struct Pilot {
    Operator a{};
    State s{};
    Metrics h{};
    Buffer<double> space;
    Buffer<int> counter;
    Buffer<Metrics> out;

    bool assess(double win = .14, double band = .036) {
        forward(a, s.x, s.d, s.u);
        backward(a, s.y, s.p, s.u);
        out.zero_async(1);
        measure<<<blocks(std::max(a.n, a.m)), nt>>>(a, s, out.p, win, band);
        checked(cudaGetLastError());
        h = out.get();
        return !h.bad && std::isfinite(h.left) && std::isfinite(h.right);
    }

    bool init(const Model &model, int steps = 3200, double scale = .55) {
        if (steps <= 0 || steps % interval) return false;
        a = model.a;
        const int m = a.m, n = a.n, total = m + n;
        space.allocate(4 * total + a.r);
        counter.allocate(1);
        counter.zero_async(1);
        out.allocate(1);
        out.zero_async(1);
        auto p = space.p;
        s = {p,
             p + n,
             p + total,
             p + total + n,
             p + 2 * total,
             p + 2 * total + n,
             p + 3 * total,
             p + 3 * total + n,
             p + 4 * total,
             counter.p};
        ones<<<blocks(std::max(m, n)), nt>>>(a, s);
        forward<true>(a, s.x, s.id, s.u);
        backward<true>(a, s.y, s.ip, s.u);
        initialize<<<blocks(std::max(m, n)), nt>>>(a, s, scale, out.p);
        checked(cudaGetLastError());
        h = out.get();
        if (h.bad) return false;
        Capture graph;
        graph.run(a, s, steps);
        return assess();
    }
};

inline double value(unsigned long long x) {
    double v;
    std::memcpy(&v, &x, sizeof(v));
    return v;
}
} // namespace ihpr_transit::pricing
