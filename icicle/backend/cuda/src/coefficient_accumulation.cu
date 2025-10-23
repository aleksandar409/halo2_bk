#include "coefficient_accumulation.cuh"
#include "icicle/backend/coefficient_accumulation_backend.h"
#include "icicle/fields/field_config.h"
#include "icicle/device.h"
#include <cuda_runtime.h>

namespace coefficient_accumulation {

using namespace field_config;

/**
 * CUDA kernel for parallel coefficient accumulation
 * Processes millions of field operations in parallel on GPU
 * 
 * Each thread handles one coefficient:
 * 1. Calculate idx = c_values[i] + m_values[i] * nof_coef
 * 2. Perform conditional field arithmetic
 * 3. Update out_buff[idx] atomically
 */
template<typename S>
__global__ void coefficient_accumulation_kernel(
    const uint32_t* c_values,
    const uint32_t* m_values,
    const S* res,
    S* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_coef) return;
    
    // Calculate target index
    const uint32_t target_idx = c_values[idx] + m_values[idx] * nof_coef;
    
    // Get values
    const S res_val = res[idx];
    const S zero = S::zero();
    
    // Atomic operations for thread safety
    // Check if current value is zero
    S current = out_buff[target_idx];
    
    if (current == zero) {
        // Atomic exchange: set to res_val if current is zero
        atomicExch((S*)&out_buff[target_idx], res_val);
    } else if (res_val != zero) {
        // Atomic addition: add res_val to current value
        atomicAdd((S*)&out_buff[target_idx], res_val);
    }
}

/**
 * CUDA implementation of coefficient accumulation
 */
eIcicleError coefficient_accumulation_cuda(
    const Device& device,
    const CoefficientAccumulationData<scalar_t>& data,
    const CoefficientAccumulationConfig& config
) {
    // Calculate grid and block dimensions
    const uint32_t block_size = 256;
    const uint32_t grid_size = (data.n_coef + block_size - 1) / block_size;
    
    // Get CUDA stream
    cudaStream_t stream = static_cast<cudaStream_t>(config.stream);
    
    // Launch kernel
    coefficient_accumulation_kernel<scalar_t><<<grid_size, block_size, 0, stream>>>(
        (const uint32_t*)data.c_values,
        (const uint32_t*)data.m_values,
        data.res,
        data.out_buff,
        data.nof_coef,
        data.n_coef
    );
    
    // Check for kernel launch errors
    cudaError_t cuda_error = cudaGetLastError();
    if (cuda_error != cudaSuccess) {
        return eIcicleError::UNKNOWN_ERROR;
    }
    
    return eIcicleError::SUCCESS;
}

// Register CUDA backend
REGISTER_COEFFICIENT_ACCUMULATION_BACKEND("CUDA", coefficient_accumulation_cuda);

} // namespace coefficient_accumulation
