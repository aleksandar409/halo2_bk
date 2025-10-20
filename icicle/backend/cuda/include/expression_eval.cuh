#pragma once

#include "icicle/fields/field_config.h"
#include <cuda_runtime.h>

namespace icicle {
namespace expression_eval {

/**
 * CUDA backend for expression evaluation on regular domain
 */
template <typename S>
cudaError_t expression_evaluation_cuda(
    const S* const* d_fixed_columns,
    const S* const* d_advice_columns,
    const S* const* d_instance_columns,
    const S* d_constants,
    const S* d_challenges,
    const int* d_rotations,
    const uint8_t* d_calculations,
    const uint32_t* d_targets,
    const uint8_t* d_value_types,
    const uint32_t* d_value_indices,
    S* d_results,
    uint32_t domain_size,
    uint32_t num_fixed,
    uint32_t num_advice,
    uint32_t num_instance,
    uint32_t num_constants,
    uint32_t num_challenges,
    uint32_t num_rotations,
    uint32_t num_calculations,
    uint32_t num_intermediates,
    int32_t rot_scale,
    int32_t isize,
    cudaStream_t stream
);

} // namespace expression_eval
} // namespace icicle

