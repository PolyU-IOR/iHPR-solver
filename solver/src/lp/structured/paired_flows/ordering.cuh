#pragma once
#include "../shared_walks/incidence.cuh"
#include <cub/device/device_radix_sort.cuh>

namespace ihpr_star::branching::order {
// Sparse ids are emitted concurrently. Use the original LP order for
// reduction indices, independently of which warp claimed a slot first.
template <class T> void sort(T *keys, T *out, int n) {
    size_t bytes = 0;
    checked(cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys, out, n));
    Buffer<unsigned char> scratch(bytes);
    checked(cub::DeviceRadixSort::SortKeys(scratch.p, bytes, keys, out, n));
}

inline void rows(int *ids, int n) {
    if (n < 2) return;
    Buffer<int> ordered(n);
    sort(ids, ordered.p, n);
    checked(cudaMemcpyAsync(ids, ordered.p, n * sizeof(int), cudaMemcpyDeviceToDevice));
}

using Key = unsigned long long;

__device__ inline Key pair(int hi, int lo) {
    return (Key(hi) << 32) | unsigned(lo);
}

__device__ inline int index(Key key) {
    return int(unsigned(key));
}

inline void permutation(Key *keys, int *ids, int *out, int n) {
    size_t bytes = 0;
    Buffer<Key> ordered(n);
    checked(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, ordered.p, ids, out, n));
    Buffer<unsigned char> scratch(bytes);
    checked(cub::DeviceRadixSort::SortPairs(scratch.p, bytes, keys, ordered.p, ids, out, n));
}

// Every transition sends mass to one child and to either a sibling
// or up to two resources. The reverse list is only built once per DAG.
struct Incoming {
    int *start, *transition;

    __device__ void record(Key *keys, int k, int a, int b, int c) const {
        int dest[3] = {a, b, c};
        for (int h = 0; h < 3; ++h) {
            int j = dest[h];
            keys[3 * k + h] = j < 0 ? ~Key(0) : pair(j, k);
            if (j >= 0) atomicAdd(start + j, 1);
        }
    }
};

__global__ void unpack(const Key *keys, int *transition, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < n) transition[j] = index(keys[j]);
}
} // namespace ihpr_star::branching::order
