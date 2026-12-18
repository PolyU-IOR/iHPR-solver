#pragma once
#include "guarded_raw.cuh"
#include <cstdint>

namespace ihpr_newton::quotient {
using U = unsigned long long;

__device__ inline U mix(U x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ inline U word(double x) {
    return mix(static_cast<U>(__double_as_longlong(x == 0. ? 0. : x)));
}

struct Tags {
    int *row, *col, *bad;
    U *r, *c;
};

// Only an equality with a positive singleton and zero right hand side
// can participate in the recovery of an eliminated variable here.
__global__ void seed(sparseMatrix a, Box b, Tags g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.n) {
        if (b.l[i] != 0. || !(b.u[i] > 0.) || !isfinite(b.c[i]) || b.c[i] < 0.) atomicExch(g.bad, 1);
        g.c[i] = (word(b.u[i]) + 3571ULL * word(b.c[i])) | 1ULL;
    }
    if (i < b.m) {
        if (!isfinite(b.b[i]) || !(b.h[i] >= b.b[i])) atomicExch(g.bad, 1);
        g.r[i] = (word(b.b[i]) + 1877ULL * word(b.h[i])) | 1ULL;
        int p = a.rowPtr[i];
        if (a.rowPtr[i + 1] == p + 1 && b.b[i] == 0. && b.h[i] == 0. && a.value[p] == 1.) {
            g.row[i] = -1;
            atomicExch(g.col + a.colIndex[p], -1);
        }
    }
}

__global__ void filter_tags(int n, int *color, U *h, int *order) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    order[i] = i;
    if (color[i] < 0) h[i] = 0;
}

__global__ void different(int n, const U *h, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = h[i] != 0 && (i == 0 || h[i] != h[i - 1]);
}

__global__ void invert(int n, int *color, const U *h, const int *order, const int *ids) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) color[order[i]] = h[i] ? ids[i] - 1 : -1;
}

__global__ void size_and_rep(int n, const int *color, int *size, int *rep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && color[i] >= 0) {
        atomicAdd(size + color[i], 1);
        atomicMin(rep + color[i], i);
    }
}

// The two color refinements alternate. A signature can only propose a
// reduction. All accepted proposals must also lift and pass raw validation.
template <bool Columns> __global__ void neighbors(sparseMatrix a, Tags g) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= a.row || g.row[i] < 0) return;
    int lane = threadIdx.x & 31;
    U sum = 0;
    for (int p = a.rowPtr[i] + lane; p < a.rowPtr[i + 1]; p += 32) {
        int j = a.colIndex[p];
        if (g.col[j] < 0) continue;
        double v = a.value[p];
        if (v != 1. && v != -1.) atomicExch(g.bad, 1);
        U tag = mix((Columns ? g.row[i] : g.col[j]) + 5381ULL);
        if (v < 0.) tag = 0ULL - tag;
        if constexpr (Columns)
            atomicAdd(g.c + j, tag);
        else
            sum += tag;
    }
    if constexpr (!Columns) {
        for (int d = 16; d; d /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, d);
        if (!lane) g.r[i] = sum;
    }
}

__global__ void refine(int n, const int *color, U *h) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && color[j] >= 0) h[j] = mix(h[j] + mix(color[j] + 19531ULL)) | 1ULL;
}

struct Sort {
    Buffer<int> idx, perm, flag, rank;
    Buffer<U> sorted;
    Buffer<unsigned char> tmp;
    size_t bytes = 0;

    void alloc(int n, U *h) {
        idx.allocate(n);
        perm.allocate(n);
        flag.allocate(n);
        rank.allocate(n);
        sorted.allocate(n);
        size_t a = 0, b = 0;
        checked(cub::DeviceRadixSort::SortPairs(nullptr, a, h, sorted.p, idx.p, perm.p, n));
        checked(cub::DeviceScan::InclusiveSum(nullptr, b, flag.p, rank.p, n));
        bytes = std::max(a, b);
        tmp.allocate(bytes);
    }

    int run(int n, int *color, U *h) {
        filter_tags<<<blocks(n), nt>>>(n, color, h, idx.p);
        size_t len = bytes;
        checked(cub::DeviceRadixSort::SortPairs(tmp.p, len, h, sorted.p, idx.p, perm.p, n));
        different<<<blocks(n), nt>>>(n, sorted.p, flag.p);
        len = bytes;
        checked(cub::DeviceScan::InclusiveSum(tmp.p, len, flag.p, rank.p, n));
        invert<<<blocks(n), nt>>>(n, color, sorted.p, perm.p, rank.p);
        checked(cudaGetLastError());
        int k = 0;
        checked(cudaMemcpy(&k, rank.p + n - 1, sizeof(k), cudaMemcpyDeviceToHost));
        return k;
    }
};

__global__ void reduced_columns(int n, Box b, const int *which, const int *sizes, double *l, double *u,
                                double *cost) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) {
        int q = which[j];
        l[j] = b.l[q];
        u[j] = b.u[q];
        cost[j] = b.c[q] * sizes[j];
    }
}

__global__ void reduced_rows(sparseMatrix a, Box b, Tags g, const int *which, sparseMatrix d, double *lo,
                             double *hi) {
    int i = blockIdx.x, p = which[i];
    if (!threadIdx.x) {
        d.rowPtr[i] = i * d.col;
        if (!i) d.rowPtr[d.row] = d.col * d.row;
        lo[i] = b.b[p];
        hi[i] = b.h[p];
    }
    for (int j = threadIdx.x; j < d.col; j += blockDim.x)
        d.colIndex[i * d.col + j] = j;
    for (int j = a.rowPtr[p] + threadIdx.x; j < a.rowPtr[p + 1]; j += blockDim.x) {
        int q = g.col[a.colIndex[j]];
        if (q >= 0) atomicAdd(d.value + i * d.col + q, a.value[j]);
    }
}

// Verify cell sums in both orientations exactly. Integral entries and integer
// class sizes keep every comparison inside the exact range of binary64.
__global__ void sums(sparseMatrix a, Tags g, const int *where, bool cols, int qr, int qc, double *dst) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= a.row || g.row[i] < 0) return;
    for (int k = a.rowPtr[i] + (threadIdx.x & 31); k < a.rowPtr[i + 1]; k += 32) {
        int j = a.colIndex[k];
        if (g.col[j] < 0) continue;
        if (cols)
            atomicAdd(dst + where[j] * qr + g.row[i], a.value[k]);
        else
            atomicAdd(dst + where[i] * qc + g.col[j], a.value[k]);
    }
}

__global__ void active_indices(int n, const int *color, int *index, int *count) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n && color[j] >= 0) index[j] = atomicAdd(count, 1);
}

__global__ void test_sums(Box b, Tags g, int qr, int qc, const int *where, const int *ids, const int *nr,
                          const int *nc, const int *rep, int count, const double *dst, const double *a,
                          bool cols) {
    int i = blockIdx.x;
    if (ids[i] < 0) return;
    int v = rep[ids[i]];
    if (!threadIdx.x) {
        bool same = cols ? (b.c[i] == b.c[v] && b.l[i] == b.l[v] && b.u[i] == b.u[v])
                         : (b.b[i] == b.b[v] && b.h[i] == b.h[v]);
        if (!same) atomicExch(g.bad, 2);
    }
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        double value = dst[where[i] * count + j];
        bool same =
            cols ? (value * nc[ids[i]] == a[j * qc + ids[i]] * nr[j]) : (value == a[ids[i] * qc + j]);
        if (!same) atomicExch(g.bad, 3);
    }
}

__global__ void unpack(Box b, Tags g, const int *nr, const int *nc, const double *X, const double *Y,
                       const double *Z, double *x, double *y, double *z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < b.n) {
        int h = g.col[i];
        x[i] = h < 0 ? 0. : X[h];
        z[i] = h < 0 ? b.c[i] : Z[h] / nc[h];
    }
    if (i < b.m) y[i] = g.row[i] < 0 ? 0. : Y[g.row[i]] / nr[g.row[i]];
}

__global__ void lost_prices(sparseMatrix a, Tags g, const double *y, double *z) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= a.row || g.row[i] < 0) return;
    for (int k = a.rowPtr[i] + (threadIdx.x & 31); k < a.rowPtr[i + 1]; k += 32) {
        int j = a.colIndex[k];
        if (g.col[j] < 0) atomicAdd(z + j, -a.value[k] * y[i]);
    }
}

__global__ void repair(sparseMatrix a, Tags g, const int *rep, double *y, double *z) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.row || g.row[i] >= 0) return;
    int j = a.colIndex[a.rowPtr[i]];
    if (rep[j] == i && z[j] < 0.) {
        y[i] = z[j];
        z[j] = 0.;
    }
}

__global__ void witnesses(sparseMatrix a, Tags g, int *rep) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.row && g.row[i] < 0) atomicMin(rep + a.colIndex[a.rowPtr[i]], i);
}

struct Reduction {
    Buffer<int> ir, ic, bad, nr, nc, rr, rc, witness;
    Buffer<U> row_key, col_key;
    Tags g{};
    Box b{};
    LP_info_gpu small{};
    int rounds = 0;
    Reduction() = default;
    Reduction(const Reduction &) = delete;

    ~Reduction() { free_lp_info_on_error(&small); }

    template <class T> void alloc(T *&ptr, int n) { checked(cudaMalloc(&ptr, size_t(n) * sizeof(T))); }

    bool verify(const LP_info_gpu &a, bool cols, int qr, int qc) {
        int n = cols ? a.n : a.m, d = cols ? qr : qc;
        const int *color = cols ? ic.p : ir.p;
        Buffer<int> map(n), count(1);
        count.zero_async(1);
        active_indices<<<blocks(n), nt>>>(n, color, map.p, count.p);
        int k = count.get();
        if (k <= 0 || 1LL * k * d > 30000000) return false;
        Buffer<double> cell(k * d);
        cell.zero_async(k * d);
        sums<<<blocks(32 * a.m), nt>>>(*a.A, g, map.p, cols, qr, qc, cell.p);
        test_sums<<<n, nt>>>(b, g, qr, qc, map.p, color, nr.p, nc.p, cols ? rc.p : rr.p, d, cell.p,
                             small.A->value, cols);
        checked(cudaGetLastError());
        return bad.get() == 0;
    }

    bool reduce(const LP_info_gpu &a) {
        int m = a.m, n = a.n, h = std::max(m, n);
        if (!a.A || a.A->rowPtr64 || a.A->colIndex64 || !a.A->rowPtr || !a.A->value || !a.A->colIndex ||
            m <= 0 || n <= 0 || h > 500000 || a.A->numElements <= 0 || a.A->numElements > 50000000)
            return false;
        b = {a.l, a.u, a.AL, a.AU, a.c, n, m};
        ir.allocate(m);
        ic.allocate(n);
        ir.zero_async(m);
        ic.zero_async(n);
        row_key.allocate(m);
        col_key.allocate(n);
        bad.allocate(1);
        bad.zero_async(1);
        g = {ir.p, ic.p, bad.p, row_key.p, col_key.p};
        seed<<<blocks(h), nt>>>(*a.A, b, g);
        checked(cudaGetLastError());
        if (bad.get()) return false;
        Sort s;
        s.alloc(h, m >= n ? row_key.p : col_key.p);
        int mr = s.run(m, ir.p, row_key.p);
        int nc0 = s.run(n, ic.p, col_key.p);
        bool stable = false;
        for (int step = 0; step < 10; step++) {
            if (mr <= 0 || nc0 <= 0 || mr > 1152 || 1LL * mr * nc0 > 10000000) return false;
            neighbors<false><<<blocks(32 * m), nt>>>(*a.A, g);
            refine<<<blocks(m), nt>>>(m, ir.p, row_key.p);
            int r = s.run(m, ir.p, row_key.p);
            if (r > 1152 || r < mr || bad.get()) return false;
            col_key.zero_async(n);
            neighbors<true><<<blocks(32 * m), nt>>>(*a.A, g);
            refine<<<blocks(n), nt>>>(n, ic.p, col_key.p);
            int c = s.run(n, ic.p, col_key.p);
            ++rounds;
            if (c < nc0 || 1LL * r * c > 10000000 || bad.get()) return false;
            if (r == mr && c == nc0) {
                stable = true;
                break;
            }
            mr = r;
            nc0 = c;
        }
        if (!stable || mr <= 0 || nc0 <= 0 || (mr * 2 >= m && nc0 * 2 >= n)) return false;
        nr.allocate(mr);
        nc.allocate(nc0);
        rr.allocate(mr);
        rc.allocate(nc0);
        nr.zero_async(mr);
        nc.zero_async(nc0);
        checked(cudaMemsetAsync(rr.p, 0x7f, sizeof(int) * mr));
        checked(cudaMemsetAsync(rc.p, 0x7f, sizeof(int) * nc0));
        size_and_rep<<<blocks(m), nt>>>(m, ir.p, nr.p, rr.p);
        size_and_rep<<<blocks(n), nt>>>(n, ic.p, nc.p, rc.p);
        small.n = nc0;
        small.m = mr;
        small.obj_constant = a.obj_constant;
        small.A = new sparseMatrix{};
        auto p = small.A;
        p->row = mr;
        p->col = nc0;
        p->numElements = mr * nc0;
        alloc(p->value, mr * nc0);
        alloc(p->colIndex, mr * nc0);
        alloc(p->rowPtr, mr + 1);
        checked(cudaMemsetAsync(p->value, 0, sizeof(double) * mr * nc0));
        alloc(small.AL, mr);
        alloc(small.AU, mr);
        alloc(small.l, nc0);
        alloc(small.u, nc0);
        alloc(small.c, nc0);
        reduced_columns<<<blocks(nc0), nt>>>(nc0, b, rc.p, nc.p, small.l, small.u, small.c);
        reduced_rows<<<mr, nt>>>(*a.A, b, g, rr.p, *p, small.AL, small.AU);
        checked(cudaGetLastError());
        if (!verify(a, false, mr, nc0) || !verify(a, true, mr, nc0)) return false;
        witness.allocate(n);
        checked(cudaMemsetAsync(witness.p, 0x7f, sizeof(int) * n));
        witnesses<<<blocks(m), nt>>>(*a.A, g, witness.p);
        checked(cudaGetLastError());
        return true;
    }

    void expand(const LP_info_gpu &a, const double *X, const double *Y, const double *Z, double *x,
                double *y, double *z) {
        unpack<<<blocks(std::max(a.m, a.n)), nt>>>(b, g, nr.p, nc.p, X, Y, Z, x, y, z);
        lost_prices<<<blocks(32 * a.m), nt>>>(*a.A, g, y, z);
        repair<<<blocks(a.m), nt>>>(*a.A, g, witness.p, y, z);
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_newton::quotient
