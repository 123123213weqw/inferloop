// Host-constant preparation that must use device libm.
//
// The Python host computed exp(A_log) with torch on the GPU. The same values
// rounded on the CPU differ by one ULP for roughly 30% of a real checkpoint's
// A_log entries, which is enough to drift away from reference tokens. A host
// language therefore does not reimplement device libm: it calls this kernel.
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define VENTURI_HOST_ABI 1
#define VENTURI_EXPORT __attribute__((visibility("default")))
#ifndef VENTURI_HOST_ARCH
#define VENTURI_HOST_ARCH 89
#endif

namespace {
thread_local std::string error_text;

__global__ void exp_kernel(const float* a, float* out, int count) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        out[i] = expf(a[i]);
}

void cuda_ok(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}  // namespace

extern "C" {
VENTURI_EXPORT int venturi_host_abi() { return VENTURI_HOST_ABI; }
VENTURI_EXPORT int venturi_host_arch() { return VENTURI_HOST_ARCH; }
VENTURI_EXPORT const char* venturi_host_error() { return error_text.c_str(); }

// out[i] = exp(a[i]) in FP32 on `device`; both pointers are device memory in
// that device's primary context. Synchronous: `out` is readable on return.
VENTURI_EXPORT int venturi_host_exp_f32(int device, const float* a, float* out, int count) {
    try {
        if (!a || !out || count <= 0) throw std::invalid_argument("invalid host exp arguments");
        int old = -1;
        cuda_ok(cudaGetDevice(&old));
        cuda_ok(cudaSetDevice(device));
        cudaDeviceProp prop{};
        cuda_ok(cudaGetDeviceProperties(&prop, device));
        if (prop.major * 10 + prop.minor != VENTURI_HOST_ARCH)
            throw std::runtime_error("host constants architecture mismatch");
        const int blocks = (count + 255) / 256;
        exp_kernel<<<blocks, 256>>>(a, out, count);
        cudaError_t error = cudaGetLastError();
        if (error == cudaSuccess) error = cudaDeviceSynchronize();
        cudaSetDevice(old);
        cuda_ok(error);
        return 0;
    } catch (const std::exception& e) {
        error_text = e.what();
        return -1;
    }
}
}
