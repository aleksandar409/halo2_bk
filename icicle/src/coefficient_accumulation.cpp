#include "icicle/backend/coefficient_accumulation_backend.h"
#include "icicle/device_api.h"
#include "icicle/errors.h"
#include "icicle/curves/params/bn254.h"

// Include CUDA header only when CUDA backend is available
#ifdef CUDA_BACKEND
#include "icicle/backend/cuda/include/coefficient_accumulation.cuh"
#endif

namespace icicle {

/**
 * Coefficient accumulation dispatcher following ICICLE pattern
 */
template<typename S>
eIcicleError coefficient_accumulation_impl(
    const S* c_values,
    const S* m_values,
    const S* res,
    S* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    const backend::CoefficientAccumulationConfig& config
) {
    // Get active device
    const Device& device = DeviceAPI::get_thread_local_device();
    
    // Dispatch based on device type
    if (strcmp(device.type, "CUDA") == 0) {
#ifdef CUDA_BACKEND
        backend::CudaCoefficientAccumulationBackend<S> backend;
        return backend.coefficient_accumulation(
            c_values,
            m_values,
            res,
            out_buff,
            nof_coef,
            n_coef,
            config
        );
#else
        // CUDA backend not available, fall back to CPU
        return coefficient_accumulation_cpu(
            c_values,
            m_values,
            res,
            out_buff,
            nof_coef,
            n_coef,
            config
        );
#endif
    } else if (strcmp(device.type, "CPU") == 0) {
        // CPU fallback implementation
        return coefficient_accumulation_cpu(
            c_values,
            m_values,
            res,
            out_buff,
            nof_coef,
            n_coef,
            config
        );
    } else {
        return eIcicleError::INVALID_DEVICE;
    }
}

/**
 * CPU fallback implementation
 */
template<typename S>
eIcicleError coefficient_accumulation_cpu(
    const S* c_values,
    const S* m_values,
    const S* res,
    S* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    const backend::CoefficientAccumulationConfig& config
) {
    const S zero = S::zero();
    
    // Sequential processing on CPU
    for (uint32_t i = 0; i < n_coef; ++i) {
        const uint32_t idx = c_values[i] + m_values[i] * nof_coef;
        const S res_val = res[i];
        S& current = out_buff[idx];
        
        if (current == zero) {
            current = res_val;
        } else if (res_val != zero) {
            current = current + res_val;
        }
    }
    
    return eIcicleError::SUCCESS;
}

// Explicit template instantiations for BN254
template eIcicleError coefficient_accumulation_impl<bn254::scalar_t>(
    const bn254::scalar_t* c_values,
    const bn254::scalar_t* m_values,
    const bn254::scalar_t* res,
    bn254::scalar_t* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    const backend::CoefficientAccumulationConfig& config
);

template eIcicleError coefficient_accumulation_cpu<bn254::scalar_t>(
    const bn254::scalar_t* c_values,
    const bn254::scalar_t* m_values,
    const bn254::scalar_t* res,
    bn254::scalar_t* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    const backend::CoefficientAccumulationConfig& config
);

} // namespace icicle
