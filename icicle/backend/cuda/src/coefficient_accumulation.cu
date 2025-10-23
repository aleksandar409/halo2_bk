#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cuda_fp16.h>
#include <cuda/std/atomic>

#include "icicle/backend/cuda/include/cuda_math.h"
#include "icicle/backend/cuda/include/cuda_mont.cuh"
#include "icicle/backend/cuda/include/utils_kernels.h"
#include "icicle/backend/cuda/include/error_translation.h"
#include "icicle/backend/cuda/include/coefficient_accumulation.cuh"
#include "icicle/curves/params/bn254.h"

namespace icicle {
namespace cuda {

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
 * Host function to launch the coefficient accumulation kernel
 */
template<typename S>
eIcicleError coefficient_accumulation_cuda(
    const S* c_values,
    const S* m_values,
    const S* res,
    S* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    cudaStream_t stream
) {
    // Calculate grid and block dimensions
    const uint32_t block_size = 256;
    const uint32_t grid_size = (n_coef + block_size - 1) / block_size;
    
    // Launch kernel
    coefficient_accumulation_kernel<S><<<grid_size, block_size, 0, stream>>>(
        (const uint32_t*)c_values,
        (const uint32_t*)m_values,
        res,
        out_buff,
        nof_coef,
        n_coef
    );
    
    // Check for kernel launch errors
    cudaError_t cuda_error = cudaGetLastError();
    if (cuda_error != cudaSuccess) {
        return eIcicleError::CUDA_ERROR;
    }
    
    return eIcicleError::eIcicleSuccess;
}

// Explicit template instantiations for BN254
template eIcicleError coefficient_accumulation_cuda<bn254::scalar_t>(
    const bn254::scalar_t* c_values,
    const bn254::scalar_t* m_values,
    const bn254::scalar_t* res,
    bn254::scalar_t* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    cudaStream_t stream
);

} // namespace cuda
} // namespace icicle
