#include "coefficient_accumulation.cuh"
#include "icicle/backend/coefficient_accumulation_backend.h"
#include "icicle/fields/field_config.h"
#include "icicle/device.h"
#include <cuda_runtime.h>
#include <iostream>
#include <cassert>
#include <cstdint>

#define CUDA_CHECK(call)                                                               \
  do {                                                                                 \
    cudaError_t _e = (call);                                                           \
    if (_e != cudaSuccess) {                                                           \
      std::cerr << "[CUDA ERROR] " << cudaGetErrorString(_e)                          \
                << " (" << _e << ") at " << __FILE__ << ":" << __LINE__ << std::endl; \
      return eIcicleError::UNKNOWN_ERROR;                                             \
    }                                                                                  \
  } while (0)

namespace coefficient_accumulation {

using namespace field_config;

// Debug function to check pointer attributes (from debug_method.cpp)
static void print_pointer_attr(const void* p, const char* name) {
    cudaPointerAttributes attr;
    cudaError_t a = cudaPointerGetAttributes(&attr, p);
    if (a == cudaErrorInvalidValue) {
        std::cout << "[CUDA DEBUG] " << name << " -> INVALID pointer (" << p << ")\n";
        return;
    } else if (a != cudaSuccess) {
        std::cout << "[CUDA DEBUG] " << name << " -> cudaPointerGetAttributes() returned error: "
                  << cudaGetErrorString(a) << "\n";
        return;
    }
    // cudaPointerAttributes layout differs across runtimes; print what we can.
#if (CUDART_VERSION >= 10000)
    std::cout << "[CUDA DEBUG] " << name << " -> type="
              << (attr.type == cudaMemoryTypeDevice ? "Device" : "Host")
              << ", device=" << attr.device
              << ", ptr=" << p << std::endl;
#else
    std::cout << "[CUDA DEBUG] " << name << " -> memoryType="
              << (attr.memoryType == cudaMemoryTypeDevice ? "Device" : "Host")
              << ", device=" << attr.device
              << ", ptr=" << p << std::endl;
#endif
}

/**
 * MINIMAL CUDA kernel for testing - does almost nothing
 * This is a test kernel to isolate the memory access issue
 */
template<typename S>
__global__ void coefficient_accumulation_kernel(
    const uint32_t* c_values,
    const uint32_t* m_values,
    const S* res,
    S* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    const uint32_t out_buff_size
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Only process the first few threads to minimize memory access
    if (idx >= 10) return; // Only process first 10 threads
    
    // Do minimal work - just read one value and write it back
    if (idx < n_coef && idx < out_buff_size) {
        // Simple read and write to test memory access
        S val = res[idx];
        out_buff[idx] = val;
    }
}

/**
 * CUDA implementation of coefficient accumulation
 */
eIcicleError coefficient_accumulation_cuda(
    const Device& device,
    const CoefficientAccumulationData<bn254::scalar_t>& data,
    const CoefficientAccumulationConfig& config
) {
    std::cout << "[CUDA DEBUG] Entering coefficient_accumulation_cuda" << std::endl;
    std::cout << "[CUDA DEBUG] n_coef=" << data.n_coef << ", nof_coef=" << data.nof_coef << std::endl;
    std::cout << "[CUDA DEBUG] raw pointers: c_values=" << data.c_values
              << ", m_values=" << data.m_values
              << ", res=" << data.res << ", out_buff=" << data.out_buff << std::endl;

    // Print pointer attributes for comprehensive debugging
    print_pointer_attr(data.c_values, "c_values");
    print_pointer_attr(data.m_values, "m_values");
    print_pointer_attr(data.res, "res");
    print_pointer_attr(data.out_buff, "out_buff");

    // Use 256 threads per block (common)
    const uint32_t block_size = 256;
    const uint64_t grid_size_full = (data.n_coef + block_size - 1) / block_size;
    std::cout << "[CUDA DEBUG] grid_size_full=" << grid_size_full
              << ", block_size=" << block_size << std::endl;

    // Interpret out_buff_size as number of elements (not bytes)
    const uint64_t out_buff_elems = 8388608ull; // element count (very large by design)
    std::cout << "[CUDA DEBUG] out_buff_elems=" << out_buff_elems
              << ", sizeof(bn254::scalar_t)=" << sizeof(bn254::scalar_t) << std::endl;

    // Basic pointer attribute sanity check for out_buff (must be device memory)
    {
        cudaPointerAttributes attr;
        cudaError_t a = cudaPointerGetAttributes(&attr, data.out_buff);
        if (a != cudaSuccess) {
            std::cerr << "[CUDA FATAL] cudaPointerGetAttributes failed for out_buff: "
                      << cudaGetErrorString(a) << std::endl;
            return eIcicleError::UNKNOWN_ERROR;
        }
#if (CUDART_VERSION >= 10000)
        if (attr.type != cudaMemoryTypeDevice) {
            std::cerr << "[CUDA FATAL] out_buff is not device memory. Aborting launch.\n";
            return eIcicleError::UNKNOWN_ERROR;
        }
#else
        if (attr.memoryType != cudaMemoryTypeDevice) {
            std::cerr << "[CUDA FATAL] out_buff is not device memory. Aborting launch.\n";
            return eIcicleError::UNKNOWN_ERROR;
        }
#endif
    }

    // Get CUDA stream
    cudaStream_t stream = static_cast<cudaStream_t>(config.stream);
    std::cout << "[CUDA DEBUG] CUDA stream: " << stream << std::endl;

    // Use a conservative grid size for testing
    const uint32_t safe_grid = static_cast<uint32_t>(std::min<uint64_t>(grid_size_full, (uint64_t)10));
    std::cout << "[CUDA DEBUG] Using safe_grid=" << safe_grid << std::endl;

    // Launch kernel
    coefficient_accumulation_kernel<bn254::scalar_t><<<safe_grid, block_size, 0, stream>>>(
        (const uint32_t*)data.c_values,
        (const uint32_t*)data.m_values,
        data.res,
        data.out_buff,
        data.nof_coef,
        data.n_coef,
        (uint32_t)out_buff_elems
    );

    // Check immediate launch error
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "[CUDA ERROR] Kernel launch failed: " << cudaGetErrorString(err) << std::endl;
        return eIcicleError::UNKNOWN_ERROR;
    }

    // Synchronize stream to catch device-side errors
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::cerr << "[CUDA ERROR] Stream synchronization failed: " << cudaGetErrorString(err) << std::endl;
        return eIcicleError::UNKNOWN_ERROR;
    }

    std::cout << "[CUDA DEBUG] Kernel finished successfully (synchronized)" << std::endl;
    return eIcicleError::SUCCESS;
}

// Register CUDA backend
REGISTER_COEFFICIENT_ACCUMULATION_BACKEND("CUDA", coefficient_accumulation_cuda);

} // namespace coefficient_accumulation
