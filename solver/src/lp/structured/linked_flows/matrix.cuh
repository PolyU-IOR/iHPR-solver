#pragma once
#include "closure.cuh"

namespace ihpr_transit::matrix {
// Each nonzero stores +/- (index+1). Multiple entries accumulate. Use a
// path matrix P = [B; E; O] and a closed-set difference matrix W. Never
// form the product WO over the full set of paths and cuts.
struct Rows {
    int m, *ptr, *id;
};

struct Table {
    Rows a{};
    Buffer<int> ptr, id;
    int size = 0;

    void reserve(int m) {
        ptr.allocate(m + 1);
        ptr.zero_async(m + 1);
        a = {m, ptr.p, nullptr};
    }

    bool allocate(int cap = 20000000) {
        scan(ptr.p, a.m + 1);
        size = read(ptr.p + a.m);
        if (size < 1 || size > cap) return false;
        id.allocate(size);
        a.id = id.p;
        return true;
    }
};

template <bool Write> __global__ void transpose(Rows a, Rows b, int *next) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= a.m) return;
    for (int k = a.ptr[i] + (threadIdx.x & 31); k < a.ptr[i + 1]; k += 32) {
        int x = a.id[k], j = abs(x) - 1;
        if (Write)
            b.id[b.ptr[j] + atomicAdd(next + j, 1)] = x < 0 ? -1 - i : i + 1;
        else
            atomicAdd(b.ptr + j, 1);
    }
}

inline bool flip(Table &a, Table &b, int m) {
    b.reserve(m);
    transpose<false><<<blocks(32 * a.a.m), nt>>>(a.a, b.a, nullptr);
    if (!b.allocate() || a.size != b.size) return false;
    Buffer<int> next(m);
    next.zero_async(m);
    transpose<true><<<blocks(32 * a.a.m), nt>>>(a.a, b.a, next.p);
    checked(cudaGetLastError());
    return true;
}

template <bool Write> __global__ void side_table(Raw g, Rows s, int *next) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= g.m || g.v[i].role != Side) return;
    for (int k = g.a.rowPtr[i]; k < g.a.rowPtr[i + 1]; k++) {
        int j = g.a.colIndex[k];
        if (Write)
            s.id[s.ptr[j] + atomicAdd(next + j, 1)] = g.v[i].tag + 1;
        else
            atomicAdd(s.ptr + j, 1);
    }
}

template <bool Write>
__global__ void columns(Raw g, const Path *paths, Rows s, Rows t, int b, int d, double *c) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= t.m) return;
    auto &p = paths[i];
    int count = 0, z = Write ? t.ptr[i] : 0;
    if (p.eq >= 0) {
        if (Write) t.id[z] = 1 + b + p.eq;
        count++;
    }
    for (int k = 0; k < p.len; k++) {
        int u = p.arc[k], j = g.e[u].match;
        if (j >= 0) {
            if (Write) t.id[z + count] = 1 + d + g.v[g.e[j].from].tag;
            count++;
        }
        if (Write) {
            for (int h = s.ptr[u]; h < s.ptr[u + 1]; h++)
                t.id[z + count++] = s.id[h];
        } else
            count += s.ptr[u + 1] - s.ptr[u];
    }
    if (!Write) {
        if (!count || count > 1024) g.reject(31);
        t.ptr[i] = count;
        c[i] = -p.cost;
    } else if (z + count != t.ptr[i + 1])
        g.reject(32);
}

__global__ void differences(closures::Family a, Rows w) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i >= w.m) return;
    int start = a.q.offset[a.part[i]], p = w.ptr[i];
    for (int k = 0; k < words; k++) {
        unsigned v = a.left[i * words + k], u = v ^ a.right[i * words + k];
        while (u) {
            int j = __ffs(u) - 1;
            int id = start + k * 32 + j + 1;
            w.id[p++] = ((v >> j) & 1u) ? id : -id;
            u &= u - 1;
        }
    }
    if (p != w.ptr[i + 1]) a.g.reject(33);
}

struct Operator {
    Rows p, pt, w, wt;
    int b, d, m, n, r;
    const double *c;

    __device__ bool free_row(int i) const { return i >= b && i < d; }
};

struct Model {
    Operator a{};
    Table side, t, p, w, wt;
    Buffer<double> c;

    bool init(Network &net, const closures::List &cuts) {
        Raw g = net.g;
        auto h = net.h;
        if (!h.rows) return false;
        side.reserve(g.n);
        side_table<false><<<blocks(g.m), nt>>>(g, side.a, nullptr);
        if (!side.allocate()) return false;
        Buffer<int> next(g.n);
        next.zero_async(g.n);
        side_table<true><<<blocks(g.m), nt>>>(g, side.a, next.p);
        const int n = h.npaths, d = h.rows + h.eq;
        c.allocate(n);
        t.reserve(n);
        columns<false><<<blocks(n), nt>>>(g, net.paths.p, side.a, t.a, h.rows, d, c.p);
        if (!net.valid() || !t.allocate(3500000)) return false;
        columns<true><<<blocks(n), nt>>>(g, net.paths.p, side.a, t.a, h.rows, d, c.p);
        if (!net.valid() || !flip(t, p, h.links + d)) return false;
        w.size = cuts.h.weight;
        w.id.allocate(w.size);
        w.a = {cuts.h.size, cuts.a.offset, w.id.p};
        differences<<<blocks(w.a.m), nt>>>(cuts.a, w.a);
        if (!net.valid() || !flip(w, wt, h.links)) return false;
        a = {p.a, t.a, w.a, wt.a, h.rows, d, d + w.a.m, n, h.links, c.p};
        return true;
    }
};

__device__ inline double sum(double x) {
    for (int s = 16; s; s /= 2)
        x += __shfl_down_sync(0xffffffffu, x, s);
    return x;
}

template <bool Absolute> __device__ inline double prod(Rows a, int i, const double *x) {
    double s = 0.;
    for (int k = a.ptr[i] + (threadIdx.x & 31); k < a.ptr[i + 1]; k += 32) {
        int j = a.id[k];
        double t = x[abs(j) - 1];
        s += Absolute || j > 0 ? t : -t;
    }
    return sum(s);
}

__device__ inline double combine(Operator a, int i, const double *y, const double *u) {
    double s = 0.;
    for (int k = a.pt.ptr[i] + (threadIdx.x & 31); k < a.pt.ptr[i + 1]; k += 32) {
        int j = a.pt.id[k] - 1;
        s += j < a.d ? y[j] : u[j - a.d];
    }
    return sum(s);
}

__global__ void forward_p(Operator a, const double *x, double *y, double *u) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= a.p.m) return;
    double v = prod<false>(a.p, i, x);
    if (!(threadIdx.x & 31)) {
        if (i < a.d)
            y[i] = v;
        else
            u[i - a.d] = v;
    }
}

template <bool Absolute> __global__ void apply(Rows a, const double *x, double *y) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= a.m) return;
    double v = prod<Absolute>(a, i, x);
    if (!(threadIdx.x & 31)) y[i] = v;
}

__global__ void transpose_p(Operator a, const double *y, const double *u, double *x) {
    int i = (blockIdx.x * nt + threadIdx.x) / 32;
    if (i >= a.n) return;
    double v = combine(a, i, y, u);
    if (!(threadIdx.x & 31)) x[i] = v;
}

template <bool Absolute = false>
inline void forward(Operator a, const double *x, double *y, double *u, cudaStream_t s = nullptr) {
    forward_p<<<blocks(32 * a.p.m), nt, 0, s>>>(a, x, y, u);
    apply<Absolute><<<blocks(32 * a.w.m), nt, 0, s>>>(a.w, u, y + a.d);
}

template <bool Absolute = false>
inline void backward(Operator a, const double *y, double *x, double *u, cudaStream_t s = nullptr) {
    apply<Absolute><<<blocks(32 * a.r), nt, 0, s>>>(a.wt, y + a.d, u);
    transpose_p<<<blocks(32 * a.n), nt, 0, s>>>(a, y, u, x);
}
} // namespace ihpr_transit::matrix
