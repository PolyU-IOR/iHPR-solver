#pragma once
#include "../../../common/lp_clock.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cub/device/device_scan.cuh>
#include <cublas_v2.h>
#include <cusolverDn.h>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

// Storage is owned by a host object. Kernels only borrow its device pointer.
// Constructors and explicit transfers can throw. Destructors never throw.
namespace ihpr_device {
inline void checked(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

inline void checked(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS operation failed");
}

inline void checked(cusolverStatus_t status) {
    if (status != CUSOLVER_STATUS_SUCCESS) throw std::runtime_error("cuSOLVER operation failed");
}

constexpr int nt = 256;

inline int blocks(int n) {
    return n / nt + (n % nt != 0);
}

// A graph with no optional incidences can legitimately have a zero-sized
// auxiliary array. Other callers must supply a positive length.
template <class T, bool AllowEmpty = false> class Buffer {
    size_t size_ = 0;

    size_t bytes(size_t count) const {
        if (count > size_) throw std::out_of_range("device buffer extent");
        return count * sizeof(T);
    }

  public:
    T *p = nullptr;
    Buffer() = default;

    explicit Buffer(size_t count) { allocate(count); }

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;

    ~Buffer() {
        if (p) (void)cudaFree(p);
    }

    void allocate(size_t count) {
        if (p || (!count && !AllowEmpty)) throw std::logic_error("invalid device allocation");
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::length_error("device allocation size overflow");
        if (count) checked(cudaMalloc(&p, count * sizeof(T)));
        size_ = count;
    }

    void reset() {
        T *old = std::exchange(p, nullptr);
        size_ = 0;
        if (old) checked(cudaFree(old));
    }

    void swap(Buffer &other) noexcept {
        std::swap(p, other.p);
        std::swap(size_, other.size_);
    }

    // cudaMemset takes a byte pattern, not a scalar value of type T.
    void fill(size_t count, int byte = 0) {
        if (count) checked(cudaMemset(p, byte, bytes(count)));
    }

    void fill_all(int byte = 0) { fill(size_, byte); }

    void zero_async(size_t count) {
        if (count) checked(cudaMemsetAsync(p, 0, bytes(count)));
    }

    T get() const {
        T value{};
        checked(cudaMemcpy(&value, p, bytes(1), cudaMemcpyDeviceToHost));
        return value;
    }
};

inline void prefix(int *data, int count) {
    size_t bytes = 0;
    checked(cub::DeviceScan::ExclusiveSum(nullptr, bytes, data, data, count));
    Buffer<unsigned char> scratch(std::max(size_t{1}, bytes));
    checked(cub::DeviceScan::ExclusiveSum(scratch.p, bytes, data, data, count));
}

struct Handles {
    cublasHandle_t bl = nullptr;
    cusolverDnHandle_t dn = nullptr;
    Handles() = default;
    Handles(const Handles &) = delete;
    Handles &operator=(const Handles &) = delete;

    void init() {
        if (bl || dn) throw std::logic_error("dense handles already initialized");
        checked(cublasCreate(&bl));
        checked(cusolverDnCreate(&dn));
    }

    ~Handles() {
        if (dn) (void)cusolverDnDestroy(dn);
        if (bl) (void)cublasDestroy(bl);
    }
};

struct Seed {
    Buffer<double> x, y;
};
} // namespace ihpr_device
