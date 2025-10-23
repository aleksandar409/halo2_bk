#pragma once

#include "icicle/backend/cuda/include/error_translation.h"
#include "icicle/backend/cuda/include/cuda_math.h"
#include "icicle/backend/cuda/include/coefficient_accumulation_backend.h"

namespace icicle {
namespace cuda {

/**
 * CUDA kernel for parallel coefficient accumulation
 * Processes millions of field operations in parallel on GPU
 * 
 * @param c_values Input array of c coefficients
 * @param m_values Input array of m coefficients  
 * @param res Input array of result values
 * @param out_buff Output buffer to accumulate into
 * @param nof_coef Number of coefficients per row
 * @param n_coef Total number of coefficients
 * @param stream CUDA stream for async execution
 * @return eIcicleError status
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
);

} // namespace cuda
} // namespace icicle
