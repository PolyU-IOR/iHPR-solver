#pragma once
#include "forest_factor.cuh"

namespace ihpr_newton::forest {
// Independent low-degree pivots, followed by a sparse Schur complement.
// Preserve the original normal pattern and store an index for every fill.
// No identifications or approximate dropping in the Schur complement.
__global__ void encode_tail(Plan p, int m, int packed, const int *where, Key *keys, int *src) {
    int i = blockIdx.x * nt + threadIdx.x;
    if (i < packed) {
        int2 a = p.tail[i];
        keys[i] = dss::key(a.x, a.y);
        src[i] = where[i];
    } else if (i < packed + m) {
        int j = i - packed;
        keys[i] = dss::key(j, j);
        src[i] = slots + p.node[j];
    }
}

__global__ void tail_csr(int nnz, int m, const Key *keys, int *rows, int *cols, int *bad) {
    int k = blockIdx.x * nt + threadIdx.x;
    if (k >= nnz) return;
    Key a = keys[k];
    int i = int(a >> 32), j = int(unsigned(a));
    if (i < 0 || i >= m || j < 0 || j > i || (k && keys[k - 1] >= a)) {
        atomicExch(bad, 1);
        return;
    }
    if (!k || int(keys[k - 1] >> 32) != i) rows[i] = k;
    cols[k] = j;
    if (k + 1 == nnz) rows[m] = nnz;
}

__global__ void transfer_tail(int n, const int *src, const double *value, double *out) {
    int k = blockIdx.x * nt + threadIdx.x;
    if (k < n) out[k] = value[src[k]];
}

struct Hybrid {
    // Limit the clique introduced by each eliminated pivot.
    int max_degree = 60;
    Symbolic sym;
    Arrays a{};
    const dss::Pattern *pattern = nullptr;
    double *x = nullptr;
    const double *rhs = nullptr;
    int n = 0, m = 0;
    Buffer<int> bad, src;
    Buffer<double> value, inverse, factors, b, y;
    dss::Pattern tail;
    dss::Factor reduced;

    void setup(const dss::Pattern &p, double *solution, const double *right, bool) {
        pattern = &p;
        x = solution;
        rhs = right;
        n = p.m;
    }

    bool order() {
        int nz = m + sym.h.packed;
        tail.n = tail.m = m;
        tail.nnz = nz;
        tail.rows.allocate(m + 1);
        tail.cols.allocate(nz);
        tail.values.allocate(nz);
        src.allocate(nz);
        Buffer<int> source(nz);
        Buffer<Key> keys(nz), sorted(nz);
        encode_tail<<<blocks(nz), nt>>>(sym.p, m, sym.h.packed, sym.sparse_index.p, keys.p, source.p);
        size_t bytes = 0;
        checked(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys.p, sorted.p, source.p, src.p, nz));
        Buffer<unsigned char> tmp(bytes);
        checked(cub::DeviceRadixSort::SortPairs(tmp.p, bytes, keys.p, sorted.p, source.p, src.p, nz));
        bad.zero_async(1);
        tail_csr<<<blocks(nz), nt>>>(nz, m, sorted.p, tail.rows.p, tail.cols.p, bad.p);
        checked(cudaGetLastError());
        return bad.get() == 0;
    }

    bool analyze() {
        if (!pattern || !sym.build(*pattern, 4096, max_degree, true)) return false;
        m = sym.h.keep;
        bad.allocate(1);
        b.allocate(m);
        y.allocate(m);
        if (!order()) return false;
        value.allocate(slots + n);
        inverse.allocate(n);
        factors.allocate(std::max(1, sym.h.entries));
        a = {value.p, inverse.p, factors.p, nullptr, nullptr, bad.p};
        reduced.setup(tail, y.p, b.p);
        return reduced.analyze();
    }

    void factor(bool first) {
        bad.zero_async(1);
        value.zero_async(slots + n);
        init<<<blocks(pattern->nnz), nt>>>(sym.p, a, pattern->values.p, pattern->nnz);
        for (auto j : sym.layers)
            eliminate<<<j.len, nt>>>(sym.p, a, j.start);
        transfer_tail<<<blocks(tail.nnz), nt>>>(tail.nnz, src.p, value.p, tail.values.p);
        checked(cudaGetLastError());
        reduced.factor(first);
    }

    int info() {
        int flag = reduced.info();
        return flag ? flag : bad.get();
    }

    void solve() {
        checked(cudaMemcpyAsync(x, rhs, n * sizeof(double), cudaMemcpyDeviceToDevice));
        for (auto j : sym.layers)
            triangular<true><<<blocks(32 * j.len), nt>>>(sym.p, a, x, j.start, j.len);
        compact<true><<<blocks(m), nt>>>(sym.p, b.p, x, m);
        reduced.solve();
        compact<false><<<blocks(m), nt>>>(sym.p, y.p, x, m);
        for (int i = int(sym.layers.size()) - 1; i >= 0; i--) {
            auto j = sym.layers[i];
            triangular<false><<<blocks(32 * j.len), nt>>>(sym.p, a, x, j.start, j.len);
        }
        checked(cudaGetLastError());
    }
};
} // namespace ihpr_newton::forest
