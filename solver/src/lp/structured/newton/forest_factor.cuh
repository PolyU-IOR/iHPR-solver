#pragma once
#include "forest_order.cuh"

namespace ihpr_newton::forest {
struct Arrays {
    double *value, *inverse, *factor, *core, *tmp;
    int *bad;
};

__global__ void init(Plan p, Arrays a, const double *values, int length) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < length) a.value[p.raw[i]] = values[i];
}

__global__ void eliminate(Plan p, Arrays a, int first) {
    __shared__ double data[limit];
    auto j = p.job[first + blockIdx.x];
    int t = threadIdx.x;
    double x = a.value[slots + j.node];
    double v = 1. / sqrt(x);
    if (!t) {
        if (!isfinite(v) || !(x > 0.)) atomicExch(a.bad, 1);
        a.inverse[j.node] = v;
    }
    if (t < j.len) {
        int k = j.first + t;
        auto e = p.edge[k];
        double l = a.value[e.y] * v;
        data[t] = a.factor[k] = l;
        atomicAdd(&a.value[slots + e.x], -l * l);
    }
    __syncthreads();
    int count = j.len * (j.len - 1) / 2;
    for (int k = t; k < count; k += nt) {
        int i = int(.5f + sqrtf(2.f * k + .25f)), u = k - i * (i - 1) / 2;
        atomicAdd(a.value + p.write[j.write + k], -data[i] * data[u]);
    }
}

__global__ void scatter(Plan p, Arrays a, int m, int count) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < m) a.core[i * (m + 1)] = a.value[slots + p.node[i]];
    if (i < count) {
        auto map = p.tail[i];
        a.core[map.y] = a.value[map.x];
    }
}

template <bool Forward> __global__ void triangular(Plan p, Arrays a, double *x, int first, int len) {
    int t = threadIdx.x % 32, k = (blockIdx.x * nt + threadIdx.x) / 32;
    if (k >= len) return;
    auto j = p.job[first + k];
    double value = (Forward && !t) ? x[j.node] * a.inverse[j.node] : 0.;
    if (Forward) value = __shfl_sync(0xffffffffu, value, 0);
    for (int t0 = t; t0 < j.len; t0 += 32) {
        int id = j.first + t0;
        int neighbor = p.edge[id].x;
        if (Forward)
            atomicAdd(x + neighbor, -a.factor[id] * value);
        else
            value += a.factor[id] * x[neighbor];
    }
    if (!Forward)
        for (int w = 16; w; w /= 2)
            value += __shfl_down_sync(0xffffffffu, value, w);
    if (!t) x[j.node] = Forward ? value : (x[j.node] - value) * a.inverse[j.node];
}

template <bool Gather> __global__ void compact(Plan p, double *small, double *x, int size) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= size) return;
    int v = p.node[i];
    if (Gather)
        small[i] = x[v];
    else
        x[v] = small[i];
}

struct Factor {
    Symbolic sym;
    Arrays a{};
    const dss::Pattern *pattern = nullptr;
    double *x = nullptr;
    const double *rhs = nullptr;
    int n = 0, m = 0, work_len = 0;
    Buffer<int> bad, status;
    Buffer<double> value, inverse, factors, core, work, tmp;
    cusolverDnHandle_t handle = nullptr;

    ~Factor() {
        if (handle) cusolverDnDestroy(handle);
    }

    void setup(const dss::Pattern &p, double *solution, const double *right, bool) {
        pattern = &p;
        x = solution;
        rhs = right;
        n = p.m;
    }

    bool analyze() {
        if (!pattern || !sym.build(*pattern)) return false;
        m = sym.h.keep;
        bad.allocate(1);
        status.allocate(1);
        value.allocate(slots + n);
        inverse.allocate(n);
        factors.allocate(std::max(sym.h.entries, 1));
        core.allocate(m * m);
        tmp.allocate(m);
        a = {value.p, inverse.p, factors.p, core.p, tmp.p, bad.p};
        checked(cusolverDnCreate(&handle));
        checked(cusolverDnDpotrf_bufferSize(handle, CUBLAS_FILL_MODE_LOWER, m, core.p, m, &work_len));
        work.allocate(std::max(1, work_len));
        return true;
    }

    void factor(bool) {
        bad.zero_async(1);
        value.zero_async(slots + n);
        core.zero_async(m * m);
        init<<<blocks(pattern->nnz), nt>>>(sym.p, a, pattern->values.p, pattern->nnz);
        for (auto j : sym.layers)
            eliminate<<<j.len, nt>>>(sym.p, a, j.start);
        scatter<<<blocks(std::max(m, sym.h.packed)), nt>>>(sym.p, a, m, sym.h.packed);
        checked(cudaGetLastError());
        checked(ihpr_time::measure(ihpr_time::Factor, [&]{ return cusolverDnDpotrf(handle, CUBLAS_FILL_MODE_LOWER, m, core.p, m, work.p, work_len, status.p); }));
    }

    int info() {
        int flag = status.get();
        return flag ? flag : bad.get();
    }

    void solve() {
        checked(cudaMemcpyAsync(x, rhs, n * sizeof(double), cudaMemcpyDeviceToDevice));
        for (auto j : sym.layers)
            triangular<true><<<blocks(32 * j.len), nt>>>(sym.p, a, x, j.start, j.len);
        compact<true><<<blocks(m), nt>>>(sym.p, tmp.p, x, m);
        checked(ihpr_time::measure(ihpr_time::Linear, [&]{ return cusolverDnDpotrs(handle, CUBLAS_FILL_MODE_LOWER, m, 1, core.p, m, tmp.p, m, status.p); }));
        compact<false><<<blocks(m), nt>>>(sym.p, tmp.p, x, m);
        for (int i = int(sym.layers.size()) - 1; i >= 0; i--) {
            auto j = sym.layers[i];
            triangular<false><<<blocks(32 * j.len), nt>>>(sym.p, a, x, j.start, j.len);
        }
        checked(cudaGetLastError());
        if (status.get()) throw std::runtime_error("core solve");
    }
};

using Boxed = GuardedModel<BoundedModel<dss::Pattern, Factor>>;
} // namespace ihpr_newton::forest
