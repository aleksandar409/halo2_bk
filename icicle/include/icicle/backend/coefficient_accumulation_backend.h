#pragma once

#include "icicle/errors.h"

// Forward declaration for CUDA stream
typedef void* cudaStream_t;

namespace icicle {
namespace backend {

/**
 * Coefficient accumulation configuration
 */
struct CoefficientAccumulationConfig {
    void* stream_handle = nullptr;
    bool is_async = false;
};

/**
 * Coefficient accumulation backend interface
 */
template<typename S>
class CoefficientAccumulationBackend {
public:
    virtual ~CoefficientAccumulationBackend() = default;
    
    virtual eIcicleError coefficient_accumulation(
        const S* c_values,
        const S* m_values,
        const S* res,
        S* out_buff,
        const uint32_t nof_coef,
        const uint32_t n_coef,
        const CoefficientAccumulationConfig& config
    ) = 0;
};

/**
 * CUDA implementation of coefficient accumulation
 */
template<typename S>
class CudaCoefficientAccumulationBackend : public CoefficientAccumulationBackend<S> {
public:
    eIcicleError coefficient_accumulation(
        const S* c_values,
        const S* m_values,
        const S* res,
        S* out_buff,
        const uint32_t nof_coef,
        const uint32_t n_coef,
        const CoefficientAccumulationConfig& config
    ) override {
        cudaStream_t stream = static_cast<cudaStream_t>(config.stream_handle);
        
        return icicle::cuda::coefficient_accumulation_cuda<S>(
            c_values,
            m_values,
            res,
            out_buff,
            nof_coef,
            n_coef,
            stream
        );
    }
};

} // namespace backend
} // namespace icicle
