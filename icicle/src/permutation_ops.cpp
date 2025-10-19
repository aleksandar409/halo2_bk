#include "icicle/permutation_ops.h"
#include "icicle/backend/cuda/permutation_ops.cuh"
#include "icicle/fields/field_config.h"

using namespace field_config;

extern "C" eIcicleError permutation_evaluation(
    const void* const* permutation_products,
    const void* fixed_cosets,
    const void* advice_cosets,
    const void* instance_cosets,
    const void* const* perm_cosets,
    const void* l0,
    const void* l_last,
    const void* l_active_row,
    const int* column_types,
    const int* column_indices,
    const void* beta,
    const void* gamma,
    const void* y,
    const void* delta_start,
    const void* extended_omega,
    void* values,
    uint32_t extended_len,
    uint32_t num_sets,
    uint32_t chunk_len,
    uint32_t num_fixed,
    uint32_t num_advice,
    uint32_t num_instance,
    uint32_t rot_scale,
    int32_t isize,
    int32_t blinding_factors,
    const PermutationConfig* config
) {
    cudaStream_t stream = config->stream 
        ? static_cast<cudaStream_t>(config->stream) 
        : nullptr;
    
    cudaError_t err = permutation::permutation_evaluation_cuda<scalar_t>(
        reinterpret_cast<const scalar_t* const*>(permutation_products),
        reinterpret_cast<const scalar_t*>(fixed_cosets),
        reinterpret_cast<const scalar_t*>(advice_cosets),
        reinterpret_cast<const scalar_t*>(instance_cosets),
        reinterpret_cast<const scalar_t* const*>(perm_cosets),
        reinterpret_cast<const scalar_t*>(l0),
        reinterpret_cast<const scalar_t*>(l_last),
        reinterpret_cast<const scalar_t*>(l_active_row),
        column_types,
        column_indices,
        reinterpret_cast<const scalar_t*>(beta),
        reinterpret_cast<const scalar_t*>(gamma),
        reinterpret_cast<const scalar_t*>(y),
        reinterpret_cast<const scalar_t*>(delta_start),
        reinterpret_cast<const scalar_t*>(extended_omega),
        reinterpret_cast<scalar_t*>(values),
        extended_len,
        num_sets,
        chunk_len,
        num_fixed,
        num_advice,
        num_instance,
        rot_scale,
        isize,
        blinding_factors,
        stream
    );
    
    if (err != cudaSuccess) {
        return eIcicleError::API_ERROR;
    }
    
    if (!config->is_async && stream) {
        cudaStreamSynchronize(stream);
    }
    
    return eIcicleError::SUCCESS;
}

