#ifndef HPRLP_AUTOTUNE_STATE_SNAPSHOT_H
#define HPRLP_AUTOTUNE_STATE_SNAPSHOT_H

#include <cuda_runtime_api.h>

#include <cstdlib>
#include <initializer_list>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace hprlp {

// Probe snapshots are byte copies, not an additional numerical state. Keep the
// ordinary device copy when it fits; an OOM moves only the backup to host RAM.
class AutotuneStateSnapshot {
public:
    struct Entry {
        void *device;
        std::size_t bytes;
    };
    using DeviceAllocator = cudaError_t (*)(void **, std::size_t);

    AutotuneStateSnapshot(std::initializer_list<Entry> entries,
                          cudaStream_t stream,
                          DeviceAllocator allocate = cudaMalloc)
        : stream_(stream) {
        for (const auto &entry : entries) {
            slots_.push_back({entry.device, entry.bytes, nullptr});
            bytes_ += entry.bytes;
        }
        try {
            check(cudaStreamSynchronize(stream_));
            for (auto &slot : slots_) {
                if (slot.bytes == 0) continue;
                const cudaError_t status = allocate(&slot.saved, slot.bytes);
                if (status == cudaErrorMemoryAllocation) {
                    release();
                    // cudaMalloc OOM is recoverable. Do not swallow an
                    // unrelated asynchronous CUDA error.
                    if (cudaPeekAtLastError() == cudaErrorMemoryAllocation)
                        (void)cudaGetLastError();
                    host_backed_ = true;
                    for (auto &host : slots_) {
                        if (host.bytes == 0) continue;
                        host.saved = std::malloc(host.bytes);
                        if (!host.saved) throw std::bad_alloc();
                    }
                    break;
                }
                check(status);
            }
            for (auto &slot : slots_) {
                if (slot.bytes == 0) continue;
                check(cudaMemcpy(slot.saved, slot.device, slot.bytes,
                    host_backed_ ? cudaMemcpyDeviceToHost
                                 : cudaMemcpyDeviceToDevice));
            }
        } catch (...) {
            release();
            throw;
        }
    }

    ~AutotuneStateSnapshot() { release(); }
    AutotuneStateSnapshot(const AutotuneStateSnapshot &) = delete;
    AutotuneStateSnapshot &operator=(const AutotuneStateSnapshot &) = delete;

    void restore() const {
        // All restores finish before the caller starts a timed probe. Host
        // storage must also outlive every queued copy into the workspace.
        check(cudaStreamSynchronize(stream_));
        for (const auto &slot : slots_) {
            if (slot.bytes == 0) continue;
            check(cudaMemcpy(slot.device, slot.saved, slot.bytes,
                host_backed_ ? cudaMemcpyHostToDevice
                             : cudaMemcpyDeviceToDevice));
        }
    }

    bool host_backed() const { return host_backed_; }
    std::size_t bytes() const { return bytes_; }

private:
    struct Slot {
        void *device;
        std::size_t bytes;
        void *saved;
    };

    static void check(cudaError_t status) {
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Autotune state snapshot: ") +
                                     cudaGetErrorString(status));
    }

    void release() noexcept {
        for (auto &slot : slots_) {
            if (!slot.saved) continue;
            if (host_backed_) std::free(slot.saved);
            else (void)cudaFree(slot.saved);
            slot.saved = nullptr;
        }
    }

    cudaStream_t stream_;
    std::vector<Slot> slots_;
    std::size_t bytes_ = 0;
    bool host_backed_ = false;
};

}  // namespace hprlp

#endif
