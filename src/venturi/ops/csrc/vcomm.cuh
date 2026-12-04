// Cross-device handoff over mapped pinned host memory. One process drives every
// device: no host participation, no stream synchronisation and no collective
// library in the steady state. Each slot carries a flag/ack pair inside the same
// mapped arena; the producer waits for the slot's previous ack, writes, fences
// system-wide and publishes a tag, the consumer waits for that tag.
//
// Synchronisation is two-level on purpose. Only block 0 spins on the mapped host
// control words, because a system-scope fence from every block serialises over
// PCIe. Block 0 then releases the remaining blocks through a device-resident
// control word, and every block reports completion through a device counter
// before block 0 publishes the next system-scope tag.
//
// Additive subsystem: VENTURI_OPS_ABI stays 18. Nothing here is selected by
// model dispatch; a caller owns slot/tag pairing explicitly. A spin is bounded
// by an explicit cycle budget and reports timeout in the mapped control block
// instead of hanging.
#pragma once
#include <cstdint>
#include <vector>

namespace vcm {

// Device-resident control words per slot: [0] ready tag, [1] done counter,
// [2] abort flag, [3] reserved.
constexpr int kDeviceWords = 4;
// Mapped host control words: flags[slots], acks[slots], status[slots], then
// reserved up to kControlWords.
constexpr int kControlWords = 256;

struct Arena {
    void* data{nullptr};
    unsigned int* ctl{nullptr};
    std::vector<void*> data_device;
    std::vector<unsigned int*> ctl_device;
    std::vector<unsigned int*> device_ctl;
    std::vector<int> devices;
    int slots{0};
    std::uint64_t slot_bytes{0};
};

__device__ __forceinline__ bool wait_device(const unsigned int* ready, const unsigned int* abort,
                                            unsigned int tag) {
    // Device-scope spin: the volatile load already bypasses L1, and the release
    // fence after acquisition orders the payload. A fence per iteration only
    // serialises the SMs that are waiting.
    while (*(volatile const unsigned int*)ready < tag) {
        if (*(volatile const unsigned int*)abort) return false;
    }
    __threadfence();
    return true;
}

__device__ __forceinline__ bool wait_system(const unsigned int* word, unsigned int tag,
                                            unsigned long long budget, unsigned int* status,
                                            unsigned int* dev, bool block0) {
    const unsigned long long start = clock64();
    while (*(volatile const unsigned int*)word < tag) {
        if (budget && clock64() - start > budget) {
            if (block0) {
                status[0] = 1u;
                dev[2] = 1u;
                __threadfence();
                *(volatile unsigned int*)dev = 0xffffffffu;
            }
            return false;
        }
    }
    __threadfence_system();
    return true;
}

template <class T>
__global__ void publish(const T* __restrict__ src, T* __restrict__ slot, std::uint64_t count,
                        unsigned int* host_flag, const unsigned int* host_ack, unsigned int* dev,
                        unsigned int tag, unsigned int need, unsigned long long budget,
                        unsigned int* status) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            if (!wait_system(host_ack, need, budget, status, dev, true)) return;
            dev[1] = 0u;
            __threadfence();
            *(volatile unsigned int*)dev = tag;
        } else if (!wait_device(dev, dev + 2, tag)) {
            return;
        }
    }
    __syncthreads();
    __threadfence_system();
    for (std::uint64_t j = i; j < count; j += stride) slot[j] = src[j];
    __threadfence_system();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&dev[1], 1u);
        if (blockIdx.x == 0) {
            while (*(volatile const unsigned int*)(dev + 1) < gridDim.x) ;
            __threadfence_system();
            status[0] = 0u;
            *(volatile unsigned int*)host_flag = tag;
        }
    }
}

template <class T>
__global__ void consume(const T* __restrict__ slot, T* __restrict__ dst, std::uint64_t count,
                        const unsigned int* host_flag, unsigned int* host_ack, unsigned int* dev,
                        unsigned int tag, unsigned long long budget, unsigned int* status) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            if (!wait_system(host_flag, tag, budget, status, dev, true)) return;
            dev[1] = 0u;
            __threadfence();
            *(volatile unsigned int*)dev = tag;
        } else if (!wait_device(dev, dev + 2, tag)) {
            return;
        }
    }
    __syncthreads();
    __threadfence_system();
    for (std::uint64_t j = i; j < count; j += stride) dst[j] = slot[j];
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&dev[1], 1u);
        if (blockIdx.x == 0) {
            while (*(volatile const unsigned int*)(dev + 1) < gridDim.x) ;
            __threadfence_system();
            status[0] = 0u;
            *(volatile unsigned int*)host_ack = tag;
        }
    }
}

// Two-rank FP32 partial reduce. The remote partial arrives through the slot; the
// local partial stays on this device. Addition order and the single final cast
// match venturi_q8_column_sum exactly.
template <class Out>
__global__ void reduce_add(const float* __restrict__ local, const float* __restrict__ slot,
                           Out* __restrict__ out, std::uint64_t count,
                           const unsigned int* host_flag, unsigned int* host_ack, unsigned int* dev,
                           unsigned int tag, unsigned long long budget, unsigned int* status) {
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            if (!wait_system(host_flag, tag, budget, status, dev, true)) return;
            dev[1] = 0u;
            __threadfence();
            *(volatile unsigned int*)dev = tag;
        } else if (!wait_device(dev, dev + 2, tag)) {
            return;
        }
    }
    __syncthreads();
    __threadfence_system();
    for (std::uint64_t j = i; j < count; j += stride)
        out[j] = cast<Out>(__fadd_rn(local[j], slot[j]));
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&dev[1], 1u);
        if (blockIdx.x == 0) {
            while (*(volatile const unsigned int*)(dev + 1) < gridDim.x) ;
            __threadfence_system();
            status[0] = 0u;
            *(volatile unsigned int*)host_ack = tag;
        }
    }
}

inline Arena* arena(void* handle) {
    if (!handle) throw std::invalid_argument("null vcomm handle");
    return static_cast<Arena*>(handle);
}

inline void validate_slot(const Arena* a, int device, int slot, std::uint64_t bytes) {
    if (device < 0 || device >= static_cast<int>(a->devices.size()))
        throw std::invalid_argument("vcomm device index out of range");
    if (slot < 0 || slot >= a->slots) throw std::invalid_argument("vcomm slot out of range");
    if (bytes == 0 || bytes > a->slot_bytes)
        throw std::invalid_argument("vcomm payload exceeds slot bytes");
}

inline dim3 grid_for(std::uint64_t count) {
    // One block per 1024 elements, capped: every extra block adds a completion
    // counter atomic and a device-scope wait, which costs more than the stores
    // it buys once the payload is large.
    const std::uint64_t blocks = (count + 1023) / 1024;
    return dim3(static_cast<unsigned>(blocks > 32 ? 32 : (blocks ? blocks : 1)));
}

}  // namespace vcm

extern "C" {

VENTURI_EXPORT int venturi_vcomm_abi() { return 1; }

VENTURI_EXPORT void* venturi_vcomm_create(int count, const int* devices, int slots,
                                         std::uint64_t slot_bytes) {
    try {
        if (count < 2 || count > 16 || !devices || slots < 1 || slots > 64 ||
            slot_bytes == 0 || slot_bytes % 16 || slot_bytes > (1ull << 31))
            throw std::invalid_argument("invalid vcomm arena geometry");
        auto* a = new vcm::Arena();
        a->slots = slots;
        a->slot_bytes = slot_bytes;
        for (int d = 0; d < count; ++d) {
            if (devices[d] < 0) throw std::invalid_argument("negative vcomm device");
            for (int e = 0; e < d; ++e)
                if (devices[e] == devices[d]) throw std::invalid_argument("duplicate vcomm device");
            a->devices.push_back(devices[d]);
        }
        check(cudaHostAlloc(&a->data, static_cast<std::size_t>(slot_bytes) * slots,
                            cudaHostAllocMapped | cudaHostAllocPortable));
        check(cudaHostAlloc(reinterpret_cast<void**>(&a->ctl),
                            vcm::kControlWords * sizeof(unsigned int),
                            cudaHostAllocMapped | cudaHostAllocPortable));
        for (int i = 0; i < vcm::kControlWords; ++i) a->ctl[i] = 0u;
        for (int d = 0; d < count; ++d) {
            check(cudaSetDevice(a->devices[d]));
            void* data_ptr = nullptr;
            unsigned int* ctl_ptr = nullptr;
            unsigned int* dev_ptr = nullptr;
            check(cudaHostGetDevicePointer(&data_ptr, a->data, 0));
            check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ctl_ptr), a->ctl, 0));
            check(cudaMalloc(&dev_ptr, static_cast<std::size_t>(slots) * vcm::kDeviceWords *
                                            sizeof(unsigned int)));
            check(cudaMemset(dev_ptr, 0,
                             static_cast<std::size_t>(slots) * vcm::kDeviceWords *
                                 sizeof(unsigned int)));
            a->data_device.push_back(data_ptr);
            a->ctl_device.push_back(ctl_ptr);
            a->device_ctl.push_back(dev_ptr);
        }
        return a;
    } catch (const std::exception& e) {
        error_text = e.what();
        return nullptr;
    }
}

VENTURI_EXPORT int venturi_vcomm_destroy(void* handle) {
    try {
        auto* a = vcm::arena(handle);
        for (std::size_t d = 0; d < a->device_ctl.size(); ++d) {
            check(cudaSetDevice(a->devices[d]));
            check(cudaFree(a->device_ctl[d]));
        }
        if (a->data) check(cudaFreeHost(a->data));
        if (a->ctl) check(cudaFreeHost(a->ctl));
        delete a;
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}

VENTURI_EXPORT int venturi_vcomm_reset(void* handle) {
    try {
        auto* a = vcm::arena(handle);
        for (int i = 0; i < vcm::kControlWords; ++i) a->ctl[i] = 0u;
        for (std::size_t d = 0; d < a->device_ctl.size(); ++d) {
            check(cudaSetDevice(a->devices[d]));
            check(cudaMemset(a->device_ctl[d], 0,
                             static_cast<std::size_t>(a->slots) * vcm::kDeviceWords *
                                 sizeof(unsigned int)));
            check(cudaDeviceSynchronize());
        }
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}

VENTURI_EXPORT int venturi_vcomm_status(void* handle, int slot, unsigned int* out) {
    try {
        auto* a = vcm::arena(handle);
        if (slot < 0 || slot >= a->slots || !out)
            throw std::invalid_argument("invalid vcomm status request");
        *out = a->ctl[2 * a->slots + slot];
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}

VENTURI_EXPORT int venturi_vcomm_publish(void* handle, int device, int slot, const void* src,
                                         std::uint64_t bytes, unsigned int tag,
                                         unsigned long long budget, void* raw_stream) {
    try {
        auto* a = vcm::arena(handle);
        vcm::validate_slot(a, device, slot, bytes);
        if (!src || tag == 0 || bytes % 16 || reinterpret_cast<std::uintptr_t>(src) % 16)
            throw std::invalid_argument("vcomm publish requires 16-byte aligned payload and tag");
        check(cudaSetDevice(a->devices[device]));
        auto* slot_ptr = static_cast<char*>(a->data_device[device]) +
                         static_cast<std::uint64_t>(slot) * a->slot_bytes;
        auto* ctl = a->ctl_device[device];
        auto* dev = a->device_ctl[device] + static_cast<std::int64_t>(slot) * vcm::kDeviceWords;
        vcm::publish<int4><<<vcm::grid_for(bytes / 16), 256, 0,
                            static_cast<cudaStream_t>(raw_stream)>>>(
            static_cast<const int4*>(src), reinterpret_cast<int4*>(slot_ptr), bytes / 16,
            ctl + slot, ctl + a->slots + slot, dev, tag, tag - 1, budget,
            ctl + 2 * a->slots + slot);
        check(cudaGetLastError());
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}

VENTURI_EXPORT int venturi_vcomm_consume(void* handle, int device, int slot, void* dst,
                                         std::uint64_t bytes, unsigned int tag,
                                         unsigned long long budget, void* raw_stream) {
    try {
        auto* a = vcm::arena(handle);
        vcm::validate_slot(a, device, slot, bytes);
        if (!dst || tag == 0 || bytes % 16 || reinterpret_cast<std::uintptr_t>(dst) % 16)
            throw std::invalid_argument("vcomm consume requires 16-byte aligned payload and tag");
        check(cudaSetDevice(a->devices[device]));
        auto* slot_ptr = static_cast<char*>(a->data_device[device]) +
                         static_cast<std::uint64_t>(slot) * a->slot_bytes;
        auto* ctl = a->ctl_device[device];
        auto* dev = a->device_ctl[device] + static_cast<std::int64_t>(slot) * vcm::kDeviceWords;
        vcm::consume<int4><<<vcm::grid_for(bytes / 16), 256, 0,
                            static_cast<cudaStream_t>(raw_stream)>>>(
            reinterpret_cast<const int4*>(slot_ptr), static_cast<int4*>(dst), bytes / 16,
            ctl + slot, ctl + a->slots + slot, dev, tag, budget, ctl + 2 * a->slots + slot);
        check(cudaGetLastError());
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}

VENTURI_EXPORT int venturi_vcomm_reduce_add(void* handle, int device, int slot, const float* local,
                                            void* out, std::uint64_t count, int dtype,
                                            unsigned int tag, unsigned long long budget,
                                            void* raw_stream) {
    try {
        auto* a = vcm::arena(handle);
        vcm::validate_slot(a, device, slot, count * sizeof(float));
        if (!local || !out || tag == 0 || count == 0 || count % 4 ||
            reinterpret_cast<std::uintptr_t>(local) % 4 || reinterpret_cast<std::uintptr_t>(out) % 4)
            throw std::invalid_argument("vcomm reduce requires 4-element aligned FP32 partials");
        if (dtype != 0 && dtype != 2)
            throw std::invalid_argument("vcomm reduce output dtype must be FP16 or FP32");
        check(cudaSetDevice(a->devices[device]));
        auto* slot_ptr = reinterpret_cast<const float*>(
            static_cast<char*>(a->data_device[device]) +
            static_cast<std::uint64_t>(slot) * a->slot_bytes);
        auto* ctl = a->ctl_device[device];
        auto* dev = a->device_ctl[device] + static_cast<std::int64_t>(slot) * vcm::kDeviceWords;
        const auto grid = vcm::grid_for(count);
        const auto stream = static_cast<cudaStream_t>(raw_stream);
        if (dtype == 0)
            vcm::reduce_add<__half><<<grid, 256, 0, stream>>>(
                local, slot_ptr, static_cast<__half*>(out), count, ctl + slot,
                ctl + a->slots + slot, dev, tag, budget, ctl + 2 * a->slots + slot);
        else
            vcm::reduce_add<float><<<grid, 256, 0, stream>>>(
                local, slot_ptr, static_cast<float*>(out), count, ctl + slot,
                ctl + a->slots + slot, dev, tag, budget, ctl + 2 * a->slots + slot);
        check(cudaGetLastError());
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}

}  // extern "C"
