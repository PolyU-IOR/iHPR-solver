#pragma once
#include "net.cuh"

namespace ihpr_transit::closures {
using U = unsigned;
using Word = unsigned long long;
constexpr int maxcuts = 90000, hashsize = 1 << 19;

struct Progress {
    int bad, size, negative, largest, weight, positive, passes;
};

struct Family {
    Groups q;
    Raw g;
    U *right, *left;
    int *part, *offset;
    Word *hash;
    Progress *p;

    __device__ int group(int j) const { return g.v[g.e[q.gate[j]].from].component; }

    __device__ U value(int i, int j, int lane) const {
        return (i < 0 ? 0u : right[i * words + lane]) | q.set(j)[lane];
    }
};

__device__ inline U mix(U x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

// A dictionary slot contains a pair of immutable references. This avoids
// spinning on unpublished payloads produced by other resident warps.
__device__ void store(Family a, int parent, int j, int k) {
    int lane = threadIdx.x % 32;
    U x = a.value(parent, j, lane), y = a.value(parent, j, lane + 32);
    if (parent >= 0) {
        bool contained = (a.right[parent * words + lane] == x && a.right[parent * words + lane + 32] == y);
        if (__all_sync(0xffffffffu, contained)) return;
        if (__all_sync(0xffffffffu, x == a.q.set(j)[lane] && y == a.q.set(j)[lane + 32])) return;
    }
    U h = mix((x + 0x9e3779b9u * (lane + 1)) ^ mix(y));
    for (int z = 16; z; z /= 2)
        h ^= __shfl_xor_sync(0xffffffffu, h, z);
    h = mix(h ^ U(k));
    Word code = (Word(parent + 1) << 32) | Word(j + 1);
    for (int attempt = 0; attempt < 96; attempt++) {
        int pos = (h + attempt) & (hashsize - 1);
        Word prev = 0;
        if (!lane) prev = atomicCAS(a.hash + pos, 0ULL, code);
        prev = __shfl_sync(0xffffffffu, prev, 0);
        if (!prev) {
            int id = 0;
            if (!lane) id = atomicAdd(&a.p->size, 1);
            id = __shfl_sync(0xffffffffu, id, 0);
            if (id >= maxcuts) {
                if (!lane) atomicMax(&a.p->bad, 1);
                return;
            }
            if (!lane) a.part[id] = k;
            a.right[id * words + lane] = x;
            a.right[id * words + lane + 32] = y;
            return;
        }
        int b = int(prev >> 32) - 1, c = int(U(prev)) - 1;
        if (a.group(c) != k) continue;
        if (__all_sync(0xffffffffu, x == a.value(b, c, lane) && y == a.value(b, c, lane + 32))) return;
    }
    if (!lane) atomicMax(&a.p->bad, 2);
}

__global__ void seed(Family a, int n) {
    int j = (blockIdx.x * nt + threadIdx.x) / 32;
    if (j < n) store(a, -1, j, a.group(j));
}

template <bool Close> __global__ void process(Family a, int first, int total) {
    int i = blockIdx.x + first;
    if (i >= total) return;
    int k = a.part[i];
    int lane = threadIdx.x & 31;
    for (int j = a.q.offset[k] + blockIdx.y * (nt / 32) + threadIdx.x / 32; j < a.q.offset[k + 1];
         j += gridDim.y * (nt / 32)) {
        if (Close) {
            bool fits = !(a.q.set(j)[lane] & ~a.right[i * words + lane]) &&
                        !(a.q.set(j)[lane + 32] & ~a.right[i * words + lane + 32]);
            if (__all_sync(0xffffffffu, fits) && !lane) {
                int bit = j - a.q.offset[k];
                atomicOr(a.left + i * words + bit / 32, 1u << (bit % 32));
            }
        } else
            store(a, i, j, k);
    }
}

__global__ void sizes(Family a, int n) {
    int id = blockIdx.x * nt + threadIdx.x;
    if (id == n) a.offset[id] = 0;
    if (id >= n) return;
    int pos = 0, neg = 0;
    for (int k = 0; k < words; k++) {
        U x = a.left[words * id + k], y = a.right[words * id + k];
        pos += __popc(x & ~y);
        neg += __popc(y & ~x);
    }
    a.offset[id] = pos + neg;
    atomicAdd(&a.p->positive, int(pos != 0));
    atomicAdd(&a.p->negative, int(neg != 0));
    atomicMax(&a.p->largest, pos + neg);
    atomicAdd(&a.p->weight, pos + neg);
}

struct List {
    Family a{};
    Buffer<U> right, left;
    Buffer<int> group, offset;
    Buffer<Progress> p;
    Progress h{};
    int passes = 0;

    bool check_state() {
        checked(cudaGetLastError());
        h = p.get();
        return h.size > 0 && h.size <= maxcuts && !h.bad;
    }

    bool init(const Network &net) {
        auto q = net.q;
        right.allocate(size_t(maxcuts) * words);
        left.allocate(size_t(maxcuts) * words);
        left.zero_async(size_t(maxcuts) * words);
        group.allocate(maxcuts);
        offset.allocate(maxcuts + 1);
        p.allocate(1);
        p.zero_async(1);
        Buffer<Word> hash(hashsize);
        hash.zero_async(hashsize);
        a = {q, net.g, right.p, left.p, group.p, offset.p, hash.p, p.p};
        seed<<<blocks(32 * net.h.links), nt>>>(a, net.h.links);
        if (!check_state()) return false;
        int first = 0;
        // Bound the number of pairs admitted to one round of device work.
        if (1LL * net.h.longest * net.h.links > 105000000) return false;
        while (first < h.size) {
            if (++passes > 24) return false;
            int total = h.size;
            process<false><<<dim3(total - first, 16), nt>>>(a, first, total);
            if (!check_state()) return false;
            first = total;
        }
        a.hash = nullptr;
        process<true><<<dim3(h.size, 16), nt>>>(a, 0, h.size);
        sizes<<<blocks(h.size + 1), nt>>>(a, h.size);
        if (!check_state() || h.weight <= 0 || h.weight > 20000000 || h.positive != h.size) return false;
        scan(a.offset, h.size + 1);
        return read(a.offset + h.size) == h.weight;
    }
};
} // namespace ihpr_transit::closures
