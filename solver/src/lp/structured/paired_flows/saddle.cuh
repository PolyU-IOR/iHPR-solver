#pragma once
#include "fractional.cuh"

namespace ihpr_star::branching::saddle {
// Price-generation pilot only. Its projected point supplies a candidate
// arc set. The final restricted solve and all checks remain independent.
using fractional::Workspace;

struct State {
    double *x, *y, *rx, *x0, *y0;
};

template <bool finish> __global__ void visits(Workspace w, State s, double alpha, double tau) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= w.a.p.n) return;
    const auto a = w.a.at;
    int first = a.rowPtr[j], last = a.rowPtr[j + 1];
    double t = tau / fmax(1., double(last - first));
    double v = s.x[j];
    double p = fmax(0., v + t * (w.col(j, s.y) - w.a.c[j]));
    double r = 2. * p - v;
    s.rx[j] = r;
    s.x[j] = finish ? p : r + alpha * (s.x0[j] - r);
}

template <bool finish> __global__ void prices(Workspace w, State s, double alpha, double tau) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    auto p = w.a.p;
    if (i >= p.m) return;
    const auto a = w.a.a;
    int first = a.rowPtr[i], last = a.rowPtr[i + 1];
    double d = 0.;
    for (int k = first; k < last; k++)
        d += a.value[k] * s.rx[a.colIndex[k]];
    double sigma = 1. / (tau * fmax(1., double(last - first)));
    double old = s.y[i], gamma = w.reg(i);
    double value = (old + sigma * (w.a.b[i] - d + gamma * w.a.ref[i])) / (1. + sigma * gamma);
    double q = i < p.eq ? value : fmin(0., value);
    double r = 2. * q - old;
    s.y[i] = finish ? q : r + alpha * (s.y0[i] - r);
    if (finish && i >= p.eq) w.now.z[p.n + i - p.eq] = -q;
}

struct Pilot {
    Workspace w{};
    State s{};
    Buffer<double> buf;

    void init(fractional::Matrix &A, double gamma) {
        w.a = A.t;
        w.prox = gamma;
        int n = A.t.p.n, m = A.t.p.m;
        w.n = n + m - A.t.p.eq;
        buf.allocate(4 * n + 3 * m);
        double *head = buf.p;
        auto take = [&](int k) {
            auto a = head;
            head += k;
            return a;
        };
        s = {take(n), take(m), take(n), take(n), take(m)};
        w.now = {s.x, take(n + m), s.y};
        checked(cudaMemsetAsync(s.y, 0, sizeof(double) * m));
        checked(cudaMemcpyAsync(s.x, w.a.initial, n * sizeof(double), cudaMemcpyDeviceToDevice));
    }

    void run(int rounds, double tau) {
        int n = w.a.p.n, m = w.a.p.m;
        for (int lap = 0; lap < rounds; lap++) {
            int count = lap < 2 ? 150 : lap == 2 ? 300 : lap == 3 ? 600 : 900;
            checked(cudaMemcpyAsync(s.x0, s.x, n * sizeof(double), cudaMemcpyDeviceToDevice));
            checked(cudaMemcpyAsync(s.y0, s.y, m * sizeof(double), cudaMemcpyDeviceToDevice));
            for (int k = 1; k < count; k++) {
                double alpha = 1. / (k + 1.);
                visits<false><<<blocks(n), nt>>>(w, s, alpha, tau);
                prices<false><<<blocks(m), nt>>>(w, s, alpha, tau);
            }
            visits<true><<<blocks(n), nt>>>(w, s, 0., tau);
            prices<true><<<blocks(m), nt>>>(w, s, 0., tau);
        }
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_star::branching::saddle
