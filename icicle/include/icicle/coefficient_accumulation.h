#pragma once

#include "icicle/errors.h"
#include "icicle/backend/coefficient_accumulation_backend.h"

namespace icicle {

/**
 * Public API for coefficient accumulation
 * 
 * @param c_values Input array of c coefficients
 * @param m_values Input array of m coefficients  
 * @param res Input array of result values
 * @param out_buff Output buffer to accumulate into
 * @param nof_coef Number of coefficients per row
 * @param n_coef Total number of coefficients
 * @param config Configuration parameters
 * @return eIcicleError status
 */
template<typename S>
eIcicleError coefficient_accumulation(
    const S* c_values,
    const S* m_values,
    const S* res,
    S* out_buff,
    const uint32_t nof_coef,
    const uint32_t n_coef,
    const backend::CoefficientAccumulationConfig& config
);

} // namespace icicle
