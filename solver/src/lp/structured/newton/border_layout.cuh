#pragma once
// Analyze a short-span block angular incidence matrix, with both coupling
// rows and high-degree columns. Every map is rediscovered from device CSR.
#include "guarded_raw.cuh"

namespace ihpr_newton::border {
struct Shape {
    int m, n, limit;
    int nlocal, g, w, t; // local columns, global columns, width, blocks
    int r, s, c, e;      // interiors/block, exterior ports, link ports, exterior rows
    int h, q, k;         // padded local height, total ports, condensed order
    int bad;
};

struct Layout {
    int *index, *map, *row, *rank, *slot, *reverse, *rows, *cols;
    Shape *count;
};

constexpr int maxDegree = 128;

__global__ void degrees(sparseMatrix a, sparseMatrix at, int cap, int *counts, int *hist) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= at.row) return;
    int d = 0;
    for (int z = at.rowPtr[j]; z < at.rowPtr[j + 1]; ++z) {
        int i = at.colIndex[z];
        d += a.rowPtr[i + 1] - a.rowPtr[i] <= cap;
        if (d > maxDegree) break;
    }
    counts[j] = d;
    atomicAdd(hist + d, 1);
}

__global__ void select_gap(Shape *v, const int *hist) {
    int tail = v->n;
    for (int d = 0; d < maxDegree; ++d) {
        tail -= hist[d];
        if (tail > 0 && tail <= 4096 && 12LL * tail <= v->n && hist[d] && !hist[d + 1]) {
            v->limit = d;
            v->g = tail;
            v->nlocal = v->n - tail;
            return;
        }
    }
    v->bad = 1;
}

__global__ void classify(int n, int lim, int *a) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) a[j] = a[j] <= lim;
}

__global__ void number_columns(Shape h, Layout p, const int *keep) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= h.n) return;
    int k = p.index[j];
    int loc = keep[j] ? k : h.nlocal + j - k;
    p.map[j] = loc;
    p.cols[loc] = j;
}

__global__ void spans(sparseMatrix a, int cap, Layout p, int2 *range, int *delta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.row) return;
    if (a.rowPtr[i + 1] - a.rowPtr[i] > cap) {
        range[i] = {-1, -1};
        return;
    }
    int lo = a.col, hi = -1;
    for (int k = a.rowPtr[i]; k < a.rowPtr[i + 1]; k++) {
        int j = p.map[a.colIndex[k]];
        if (j < p.count->nlocal) {
            lo = min(lo, j);
            hi = max(hi, j);
        }
    }
    if (hi < 0) {
        atomicExch(&p.count->bad, 2);
        return;
    }
    range[i] = {lo, hi};
    if (lo != hi) {
        atomicAdd(delta + lo, 1);
        atomicAdd(delta + hi, -1);
    }
}

__global__ void intervals(int n, const int *cross, int *hist) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n || cross[j] > 2) return;
    int k = j - 1;
    while (k >= 0 && j - k <= 1024 && cross[k] > 2)
        --k;
    if (j - k <= 1024) atomicAdd(hist + j - k, 1);
}

__global__ void width(Shape *v, const int *hist) {
    int best = 1;
    for (int j = 2; j <= 1024; j++)
        if (hist[j] > hist[best]) best = j;
    if (best < 24 || hist[best] < 3 || v->nlocal % best) {
        v->bad = 3;
        return;
    }
    v->w = best;
    v->t = v->nlocal / best;
}

__global__ void assign_rows(Shape h, Layout p, const int2 *range, const int *cross, int *tally) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h.t && cross[(i + 1) * h.w - 1] > 4) atomicExch(&p.count->bad, 4);
    if (i >= h.m) return;
    int2 f = range[i];
    int a = f.x / h.w, b = f.y / h.w;
    if (b > a + 1) atomicExch(&p.count->bad, 5);
    if (f.x < 0 || a != b) {
        p.row[i] = -1;
        p.rank[i] = atomicAdd(&p.count->e, 1);
    } else {
        int pos = atomicAdd(tally + a, 1);
        p.row[i] = a;
        p.rank[i] = pos;
        atomicMax(&p.count->r, pos + 1);
    }
}

// Exterior rows may contain a term from every block. Scatter each
// row with a whole CTA and elect one writer for the reverse row map.
__global__ void mark(Shape h, Layout p, sparseMatrix a, const int *tally) {
    int i = blockIdx.x;
    if (!threadIdx.x && i < h.t && !tally[i]) atomicExch(&p.count->bad, 6);
    if (i >= a.row) return;
    int b = p.row[i];
    if (!threadIdx.x) {
        if (b >= 0)
            p.rows[b * h.r + p.rank[i]] = i;
        else
            p.rows[h.t * h.r + p.rank[i]] = i;
    }
    for (int u = a.rowPtr[i] + threadIdx.x; u < a.rowPtr[i + 1]; u += blockDim.x) {
        int j = p.map[a.colIndex[u]];
        if (j < h.nlocal && b < 0) atomicExch(p.slot + (j / h.w) * h.k + p.rank[i], 1);
        if (j >= h.nlocal && b >= 0) atomicExch(p.slot + b * h.k + h.e + j - h.nlocal, 1);
    }
}

// Each warp packs a sorted list of distinct external row or link coordinates.
__global__ void enumerate(Shape h, Layout p, bool store) {
    int b = blockIdx.x, lane = threadIdx.x;
    for (int pass = 0; pass < 2; pass++) {
        int n = pass ? h.g : h.e, shift = pass ? h.e : 0;
        int off = 0;
        for (int col = lane; col < ((n + 31) / 32) * 32; col += 32) {
            int j = col + shift;
            bool used = col < n && p.slot[b * h.k + j] != 0;
            unsigned bits = __ballot_sync(0xffffffffu, used);
            if (store && used) {
                int pos = (pass ? h.s : 0) + off + __popc(bits & ((1u << lane) - 1u));
                p.slot[b * h.k + j] = pos;
                p.reverse[b * h.q + pos] = j;
            }
            off += __popc(bits);
        }
        if (!store && lane == 0) atomicMax(pass ? &p.count->c : &p.count->s, off);
    }
}

// Column-major tiles with local rows first and exterior rows in their slots.
struct Tiles {
    double *m, *w, *d, *local, *direct, *global;
};

__global__ void unpack(Shape h, Layout p, sparseMatrix a, Tiles o) {
    int i = blockIdx.x;
    int b = p.row[i], x = p.rank[i];
    for (int u = a.rowPtr[i] + threadIdx.x; u < a.rowPtr[i + 1]; u += blockDim.x) {
        int j = p.map[a.colIndex[u]];
        double v = a.value[u];
        if (j < h.nlocal) {
            int k = j / h.w;
            int row = b < 0 ? h.r + p.slot[k * h.k + x] : x;
            o.m[(k * h.w + j % h.w) * h.h + row] = v;
        } else if (b >= 0) {
            int pos = p.slot[b * h.k + h.e + j - h.nlocal] - h.s;
            o.local[(b * h.c + pos) * h.r + x] = v;
        } else
            o.direct[x + h.e * (j - h.nlocal)] = v;
    }
}

struct Pattern {
    Shape h{};
    Layout p{};
    Tiles o{};
    Buffer<int> map, index, row, rank, slot, reverse, rows, cols;
    Buffer<double> m, scaled, normal, local, direct, global;
    Buffer<Shape> dims;
    const double *weight = nullptr;

    void put() { checked(cudaMemcpy(dims.p, &h, sizeof(h), cudaMemcpyHostToDevice)); }

    bool build(const LP_info_gpu &d) {
        h.m = d.m;
        h.n = d.n;
        if (!d.A || !d.AT || d.A->rowPtr64 || d.AT->rowPtr64 || d.A->colIndex64 || d.AT->colIndex64 ||
            h.m < 32 || h.n < 72 || h.n > 4000000 || h.m > 2000000)
            return false;
        int n = h.n, a = h.m, cap = std::max(192, n / 200);
        dims.allocate(1);
        put();
        map.allocate(n);
        index.allocate(n);
        row.allocate(a);
        rank.allocate(a);
        cols.allocate(n);
        p = {index.p, map.p, row.p, rank.p, nullptr, nullptr, nullptr, cols.p, dims.p};
        Buffer<int> tmp(n), hist(1025), cross(n);
        hist.zero_async(1025);
        degrees<<<blocks(n), nt>>>(*d.A, *d.AT, cap, tmp.p, hist.p);
        select_gap<<<1, 1>>>(dims.p, hist.p);
        checked(cudaGetLastError());
        h = dims.get();
        if (h.bad) return false;
        classify<<<blocks(n), nt>>>(n, h.limit, tmp.p);
        size_t u = 0, v = 0;
        checked(cub::DeviceScan::ExclusiveSum(nullptr, u, tmp.p, index.p, n));
        checked(cub::DeviceScan::InclusiveSum(nullptr, v, tmp.p, cross.p, h.nlocal));
        Buffer<unsigned char> scratch(std::max(u, v));
        checked(cub::DeviceScan::ExclusiveSum(scratch.p, u, tmp.p, index.p, n));
        number_columns<<<blocks(n), nt>>>(h, p, tmp.p);
        tmp.zero_async(n);
        hist.zero_async(1025);
        Buffer<int2> range(a);
        spans<<<blocks(a), nt>>>(*d.A, cap, p, range.p, tmp.p);
        checked(cub::DeviceScan::InclusiveSum(scratch.p, v, tmp.p, cross.p, h.nlocal));
        intervals<<<blocks(h.nlocal), nt>>>(h.nlocal, cross.p, hist.p);
        width<<<1, 1>>>(dims.p, hist.p);
        checked(cudaGetLastError());
        h = dims.get();
        if (h.bad || h.t > 30000) return false;
        tmp.zero_async(h.t);
        assign_rows<<<blocks(std::max(a, h.t)), nt>>>(h, p, range.p, cross.p, tmp.p);
        checked(cudaGetLastError());
        h = dims.get();
        h.k = h.e + h.g;
        if (h.bad || h.r <= 0 || h.r > 256 || h.e <= 0 || h.k > 4800 || 1LL * h.t * h.k > 20000000)
            return false;
        slot.allocate(h.t * h.k);
        slot.zero_async(h.t * h.k);
        rows.allocate(h.t * h.r + h.e);
        checked(cudaMemsetAsync(rows.p, 0xff, sizeof(int) * (h.t * h.r + h.e)));
        p.slot = slot.p;
        p.rows = rows.p;
        mark<<<std::max(a, h.t), 256>>>(h, p, *d.A, tmp.p);
        enumerate<<<h.t, 32>>>(h, p, false);
        checked(cudaGetLastError());
        auto limits = dims.get();
        h.s = limits.s;
        h.c = limits.c;
        h.q = h.s + h.c;
        h.h = h.r + h.s;
        if (limits.bad || !h.s || !h.c || h.q > 128 || 1LL * h.h * h.nlocal > 180000000 ||
            1LL * h.h * h.h * h.t > 90000000 || 1LL * h.q * h.q * h.t > 30000000)
            return false;
        reverse.allocate(h.t * h.q);
        checked(cudaMemsetAsync(reverse.p, 0xff, sizeof(int) * h.t * h.q));
        p.reverse = reverse.p;
        enumerate<<<h.t, 32>>>(h, p, true);
        int len = h.h * h.nlocal;
        m.allocate(len);
        m.zero_async(len);
        scaled.allocate(len);
        normal.allocate(h.h * h.h * h.t);
        local.allocate(h.r * h.c * h.t);
        local.zero_async(h.r * h.c * h.t);
        direct.allocate(h.e * h.g);
        direct.zero_async(h.e * h.g);
        global.allocate(h.k * h.k);
        o = {m.p, scaled.p, normal.p, local.p, direct.p, global.p};
        unpack<<<a, 256>>>(h, p, *d.A, o);
        checked(cudaGetLastError());
        return true;
    }

    void update(const double *d) { weight = d; }
};
} // namespace ihpr_newton::border
