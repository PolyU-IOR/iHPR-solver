#pragma once
#include "price.cuh"

namespace ihpr_transit::restriction {
using namespace ihpr_transit::pricing;

// Restrict only the linear solves. Inclusion is recomputed from the
// full path/cut pressures. A positive coordinate can never be dropped.
struct Index {
    int *col, *row, *x, *y;
    int m, n;
};

__global__ void flags(Operator a, State s, Index p, double win, double band) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < a.n) p.col[j] = int(s.x[j] > 0. || s.p[j] - a.c[j] <= win);
    if (j < a.m) p.row[j] = int(s.y[j] > 0. || a.free_row(j) || s.d[j] - 1. >= -band);
}

__global__ void assign(Operator a, Index p) {
    int j = blockIdx.x * nt + threadIdx.x;
    if (j < a.n && p.col[j + 1] != p.col[j]) p.x[p.col[j]] = j;
    if (j < a.m && p.row[j + 1] != p.row[j]) p.y[p.row[j]] = j;
}

__global__ void form(Operator a, Index p, double *t) {
    int col = blockIdx.x;
    int i = p.x[col], lane = threadIdx.x & 31;
    for (int k = a.pt.ptr[i] + threadIdx.x / 32; k < a.pt.ptr[i + 1]; k += nt / 32) {
        int j = a.pt.id[k] - 1;
        if (j < a.d) {
            if (lane == 0 && p.row[j + 1] != p.row[j]) atomicAdd(t + p.n * p.row[j] + col, 1.);
        } else {
            int r = j - a.d;
            for (int u = a.wt.ptr[r] + lane; u < a.wt.ptr[r + 1]; u += 32) {
                int e = a.wt.id[u], row = a.d + abs(e) - 1;
                if (p.row[row + 1] != p.row[row]) atomicAdd(t + p.n * p.row[row] + col, e < 0 ? -1. : 1.);
            }
        }
    }
}

struct Select {
    Index p{};
    Buffer<int> col, row, x, y;

    bool init(Pilot &pilot, double win, double band) {
        auto a = pilot.a;
        col.allocate(a.n + 1);
        col.zero_async(a.n + 1);
        row.allocate(a.m + 1);
        row.zero_async(a.m + 1);
        p.col = col.p;
        p.row = row.p;
        flags<<<blocks(std::max(a.m, a.n)), nt>>>(a, pilot.s, p, win, band);
        scan(p.col, a.n + 1);
        scan(p.row, a.m + 1);
        p.m = read(p.row + a.m);
        p.n = read(p.col + a.n);
        if (p.n < 1 || p.m < 1 || p.n > 2304 || p.m > 7200 || 1LL * p.m * p.n > 11600000) return false;
        x.allocate(p.n);
        y.allocate(p.m);
        p.x = x.p;
        p.y = y.p;
        assign<<<blocks(std::max(a.m, a.n)), nt>>>(a, p);
        checked(cudaGetLastError());
        return true;
    }
};

struct Block {
    ihpr_newton::Pattern pat;
    Index p{};
    Operator a{};

    void fill(Pilot &pilot, Index ind) {
        p = ind;
        a = pilot.a;
        pat.m = p.n;
        pat.n = p.m;
        pat.a.allocate(p.n * p.m);
        pat.scaled.allocate(p.n * p.m);
        pat.mat.allocate(p.n * p.n);
        pat.a.zero_async(p.n * p.m);
        form<<<p.n, nt>>>(a, p, pat.a.p);
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_transit::restriction
