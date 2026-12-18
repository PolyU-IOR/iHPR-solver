#pragma once
#include "../structured/common/device.cuh"

#include <cub/device/device_scan.cuh>
#include <memory>

namespace ihpr_difference {

using ihpr_device::Buffer;

using Label = unsigned long long;

struct Arc {
    int tail, head, weight;
};

__device__ inline bool eligible(int a, int b, double va, double vb, double lo, double hi) {
    return a != b && va == -vb && fabs(va) == 1. && isinf(hi) && hi > 0. && fabs(lo) <= 5.e8 &&
           2. * lo == trunc(2. * lo);
}

__global__ void enumerate(sparseMatrix M, const double *lo, const double *hi, Arc *edges, int *out_degree,
                          int *in_degree) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M.row) return;
    edges[i] = {-1, -1, 0};
    const int p = M.rowPtr[i];
    if (M.rowPtr[i + 1] - p != 2) return;
    const int a = M.colIndex[p], b = M.colIndex[p + 1];
    const double va = M.value[p], vb = M.value[p + 1];
    if (!eligible(a, b, va, vb, lo[i], hi[i])) return;
    const int t = va < 0. ? a : b, h = va < 0. ? b : a;
    edges[i] = {t, h, static_cast<int>(2. * lo[i])};
    atomicAdd(out_degree + t, 1);
    atomicAdd(in_degree + h, 1);
}

__global__ void adjacency(int m, const Arc *edges, int *start_out, int *start_in, int *outgoing,
                          int *incoming) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || edges[i].head < 0) return;
    outgoing[atomicAdd(start_out + edges[i].tail, 1)] = i;
    incoming[atomicAdd(start_in + edges[i].head, 1)] = i;
}

__global__ void relax(int m, const Arc *edges, const Label *old, Label *next) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m || edges[i].head < 0) return;
    const auto e = edges[i];
    const long long w = static_cast<long long>(old[e.tail]) + e.weight;
    if (w > static_cast<long long>(old[e.head])) atomicMax(next + e.head, static_cast<Label>(w));
}

__device__ inline long long rank_of(const Arc &e, const Label *p) {
    return static_cast<long long>(p[e.head]) - static_cast<long long>(p[e.tail]) - e.weight;
}

__device__ inline bool earlier(const Arc &e, const Label *p, int j, long long r, int i) {
    const long long s = rank_of(e, p);
    return s < r || (s == r && j < i);
}

// Every witness must have strictly smaller (rank, row index). This proves
// substitution terminates even if the difference subsystem contains cycles.
__device__ inline bool redundant(int i, const Arc *edges, const Label *p, const int *out_ptr,
                                 const int *in_ptr, const int *outgoing, const int *incoming) {
    const Arc e = edges[i];
    if (e.head < 0) return false;
    const int start = out_ptr[e.tail], end = out_ptr[e.tail + 1];
    const int first = in_ptr[e.head], last = in_ptr[e.head + 1];
    if (end - start > 256 || last - first > 256) return false;
    const long long rank = rank_of(e, p);
    for (int a = start; a < end; ++a) {
        const int j = outgoing[a];
        const Arc u = edges[j];
        if (!earlier(u, p, j, rank, i)) continue;
        if (u.head == e.head && u.weight >= e.weight) return true;
        for (int b = first; b < last; ++b) {
            const int k = incoming[b];
            const Arc v = edges[k];
            if (u.head == v.tail && u.weight + v.weight >= e.weight && earlier(v, p, k, rank, i))
                return true;
        }
    }
    return false;
}

__global__ void mark(int m, const Arc *edges, const Label *p, const int *out_ptr, const int *in_ptr,
                     const int *outgoing, const int *incoming, int *removed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == m) removed[m] = 0;
    if (i >= m) return;
    removed[i] = redundant(i, edges, p, out_ptr, in_ptr, outgoing, incoming) ? 1 : 0;
}

// A multiset hash is a lookup hint only. Every accepted implication is checked
// against the unit coefficients, every variable index and the integerized sides.
__device__ inline unsigned token(int j, int sign) {
    unsigned u = (static_cast<unsigned>(j) << 1) | static_cast<unsigned>(sign < 0);
    u ^= u >> 16;
    u *= 0x7feb352dU;
    u ^= u >> 15;
    u *= 0x846ca68bU;
    return u ^ (u >> 16);
}

struct Pattern {
    long long rank;
    unsigned code;
    int right, next;
};

constexpr int max_terms = 16;

__global__ void index_patterns(sparseMatrix M, const double *lo, const double *hi, const Label *p,
                               int *bucket, unsigned mask, Pattern *table) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M.row) return;
    table[i].next = -2;
    const int first = M.rowPtr[i], end = M.rowPtr[i + 1];
    if (end - first < 3 || end - first > max_terms || !(isinf(hi[i]) && hi[i] > 0.) ||
        !(fabs(lo[i]) <= 5.e8) || 2. * lo[i] != trunc(2. * lo[i]))
        return;
    const int rhs = static_cast<int>(2. * lo[i]);
    long long rank = -static_cast<long long>(rhs);
    unsigned code = 0U;
    for (int a = first; a < end; ++a) {
        if (fabs(M.value[a]) != 1.) return;
        const int j = M.colIndex[a], sign = M.value[a] > 0. ? 1 : -1;
        for (int b = first; b < a; ++b)
            if (M.colIndex[b] == j) return;
        code += token(j, sign);
        rank += sign * static_cast<long long>(p[j]);
    }
    const int next = atomicExch(bucket + (code & mask), i);
    table[i] = {rank, code, rhs, next};
}

__device__ inline bool earlier_pattern(sparseMatrix M, const int *bucket, unsigned mask,
                                       const Pattern *table, int i, unsigned code, int pos, int into,
                                       int extra) {
    const int first = M.rowPtr[i], end = M.rowPtr[i + 1];
    const Pattern cur = table[i];
    for (int j = bucket[code & mask]; j >= 0; j = table[j].next) {
        const Pattern other = table[j];
        if (other.code != code || other.right + extra < cur.right || other.rank > cur.rank ||
            (other.rank == cur.rank && j >= i) || M.rowPtr[j + 1] - M.rowPtr[j] != end - first)
            continue;
        bool ok = true;
        for (int a = first; ok && a < end; ++a) {
            int want = a == pos ? into : M.colIndex[a];
            bool seen = false;
            for (int b = M.rowPtr[j]; b < M.rowPtr[j + 1]; ++b) {
                if (M.colIndex[b] == want && M.value[b] == M.value[a]) {
                    seen = true;
                    break;
                }
            }
            ok = seen;
        }
        if (ok) return true;
    }
    return false;
}

__global__ void substitute(sparseMatrix M, const Arc *edges, const int *out_ptr, const int *in_ptr,
                           const int *outgoing, const int *incoming, const int *bucket, unsigned mask,
                           const Pattern *table, int *removed, int *skipped) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == M.row) skipped[i] = 0;
    if (i >= M.row) return;
    int first = M.rowPtr[i], end = M.rowPtr[i + 1];
    bool omit = removed[i] != 0;
    if (table[i].next != -2) {
        unsigned code = table[i].code;
        omit = earlier_pattern(M, bucket, mask, table, i, code, -1, -1, 0);
        for (int a = first; a < end && !omit; ++a) {
            const int j = M.colIndex[a], sign = M.value[a] > 0. ? 1 : -1;
            const int *ptr = sign > 0 ? in_ptr : out_ptr;
            if (ptr[j + 1] - ptr[j] > 256) continue;
            unsigned base = code - token(j, sign);
            for (int k = ptr[j]; k < ptr[j + 1]; ++k) {
                Arc d = edges[(sign > 0 ? incoming : outgoing)[k]];
                const int into = sign > 0 ? d.tail : d.head;
                bool repeated = false;
                for (int p = first; p < end; ++p)
                    if (M.colIndex[p] == into) {
                        repeated = true;
                        break;
                    }
                if (!repeated && earlier_pattern(M, bucket, mask, table, i, base + token(into, sign), a,
                                                 into, d.weight)) {
                    omit = true;
                    break;
                }
            }
        }
    }
    removed[i] = omit ? 1 : 0;
    skipped[i] = omit ? end - first : 0;
}

__global__ void pack(sparseMatrix M, const double *lo, const double *hi, const int *removed,
                     const int *nzoff, int *row_map, sparseMatrix B, double *low, double *high) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > M.row) return;
    const int skipped = removed[i];
    if (i < M.row && skipped != removed[i + 1]) return;
    const int k = i - skipped;
    B.rowPtr[k] = M.rowPtr[i] - nzoff[i];
    if (i == M.row) return;
    row_map[k] = i;
    low[k] = lo[i];
    high[k] = hi[i];
    for (int a = M.rowPtr[i]; a < M.rowPtr[i + 1]; ++a) {
        B.colIndex[a - nzoff[i]] = M.colIndex[a];
        B.value[a - nzoff[i]] = M.value[a];
    }
}

__global__ void scatter(int n, const int *indices, const double *y, double *expanded) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) expanded[indices[i]] = y[i];
}

struct Reduction {
    Buffer<int> row_map;
    int before = 0, after = 0;

    void reduce(LP_info_gpu &model) {
        constexpr int block = 256;
        const int m = model.m, n = model.n;
        if (m < 4096 || m > 4000000 || n <= 0 || m < 2LL * n || !model.A || model.AT ||
            model.A->numElements > 4LL * m || !model.A->rowPtr || !model.A->colIndex || !model.A->value)
            return;
        const int blocks = (m + block) / block;
        Buffer<int> out, in, loc_out, loc_in, list_out, list_in, removed;
        Buffer<Arc> edges;
        out.allocate(n + 1);
        in.allocate(n + 1);
        CUDA_CHECK(cudaMemset(out.p, 0, (n + 1) * sizeof(int)));
        CUDA_CHECK(cudaMemset(in.p, 0, (n + 1) * sizeof(int)));
        edges.allocate(m);
        enumerate<<<blocks, block>>>(*model.A, model.AL, model.AU, edges.p, out.p, in.p);
        CUDA_CHECK(cudaGetLastError());

        Buffer<unsigned char> temp;
        removed.allocate(m + 1);
        size_t space = 0, space_rows = 0;
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, space, out.p, out.p, n + 1));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, space_rows, removed.p, removed.p, m + 1));
        temp.allocate(std::max(space, space_rows));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.p, space, out.p, out.p, n + 1));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.p, space, in.p, in.p, n + 1));
        int count = 0;
        CUDA_CHECK(cudaMemcpy(&count, out.p + n, sizeof(int), cudaMemcpyDeviceToHost));
        if (count < m / 3) return;
        loc_out.allocate(n);
        loc_in.allocate(n);
        list_out.allocate(count);
        list_in.allocate(count);
        CUDA_CHECK(cudaMemcpyAsync(loc_out.p, out.p, n * sizeof(int), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpyAsync(loc_in.p, in.p, n * sizeof(int), cudaMemcpyDeviceToDevice));
        adjacency<<<blocks, block>>>(m, edges.p, loc_out.p, loc_in.p, list_out.p, list_in.p);
        CUDA_CHECK(cudaGetLastError());
        Buffer<Label> a, b;
        a.allocate(n);
        b.allocate(n);
        CUDA_CHECK(cudaMemset(a.p, 0, n * sizeof(Label)));
        for (int r = 0; r < 64; ++r) {
            CUDA_CHECK(cudaMemcpyAsync(b.p, a.p, n * sizeof(Label), cudaMemcpyDeviceToDevice));
            relax<<<blocks, block>>>(m, edges.p, a.p, b.p);
            CUDA_CHECK(cudaGetLastError());
            a.swap(b);
        }
        mark<<<blocks, block>>>(m, edges.p, a.p, out.p, in.p, list_out.p, list_in.p, removed.p);
        CUDA_CHECK(cudaGetLastError());
        unsigned size = 1;
        while (size < static_cast<unsigned>(m))
            size <<= 1;
        Buffer<Pattern> table;
        Buffer<int> bucket, nzoff;
        table.allocate(m);
        bucket.allocate(size);
        nzoff.allocate(m + 1);
        CUDA_CHECK(cudaMemset(bucket.p, -1, sizeof(int) * size));
        index_patterns<<<blocks, block>>>(*model.A, model.AL, model.AU, a.p, bucket.p, size - 1, table.p);
        CUDA_CHECK(cudaGetLastError());
        substitute<<<blocks, block>>>(*model.A, edges.p, out.p, in.p, list_out.p, list_in.p, bucket.p,
                                      size - 1, table.p, removed.p, nzoff.p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.p, space_rows, nzoff.p, nzoff.p, m + 1));
        CUDA_CHECK(cub::DeviceScan::ExclusiveSum(temp.p, space_rows, removed.p, removed.p, m + 1));
        int deleted = 0;
        CUDA_CHECK(cudaMemcpy(&deleted, removed.p + m, sizeof(int), cudaMemcpyDeviceToHost));
        int drop_nnz = 0;
        CUDA_CHECK(cudaMemcpy(&drop_nnz, nzoff.p + m, sizeof(int), cudaMemcpyDeviceToHost));
        const auto nnz = model.A->numElements - drop_nnz;
        if (deleted < m / 8 || deleted >= m || nnz <= 0) return;
        LP_info_gpu replacement{};
        auto cleanup = hprlp::make_scope_exit([&] { free_lp_info_on_error(&replacement); });
        replacement.A = new sparseMatrix{};
        auto &B = *replacement.A;
        B.row = m - deleted;
        B.col = n;
        B.numElements = nnz;
        CUDA_CHECK(cudaMalloc(&B.rowPtr, (B.row + 1) * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&B.colIndex, nnz * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&B.value, nnz * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&replacement.AL, B.row * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&replacement.AU, B.row * sizeof(double)));
        row_map.allocate(B.row);
        pack<<<blocks, block>>>(*model.A, model.AL, model.AU, removed.p, nzoff.p, row_map.p, B,
                                replacement.AL, replacement.AU);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(0));
        before = m;
        after = B.row;
        model.m = after;
        std::swap(model.A, replacement.A);
        std::swap(model.AL, replacement.AL);
        std::swap(model.AU, replacement.AU);
    }

    void expand(const double *reduced, Buffer<double>& full) const {
        full.allocate(before);
        CUDA_CHECK(cudaMemset(full.p, 0, before * sizeof(double)));
        scatter<<<(after + 255) / 256, 256>>>(after, row_map.p, reduced, full.p);
        CUDA_CHECK(cudaGetLastError());
    }

    void restore(HPRLP_results &result) {
        if (!before || !result.y) return;
        Buffer<double> reduced, full;
        reduced.allocate(after);
        CUDA_CHECK(cudaMemcpy(reduced.p, result.y, after * sizeof(double), cudaMemcpyHostToDevice));
        expand(reduced.p, full);
        std::unique_ptr<double, decltype(&std::free)> y(
            static_cast<double *>(std::malloc(before * sizeof(double))), &std::free);
        if (!y) throw std::bad_alloc();
        CUDA_CHECK(cudaMemcpy(y.get(), full.p, before * sizeof(double), cudaMemcpyDeviceToHost));
        std::free(result.y);
        result.y = y.release();
        row_map.reset();
    }
};

} // namespace ihpr_difference
