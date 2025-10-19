#include "permutation_ops.cuh"
#include "icicle/backend/permutation_ops_backend.h"
#include "icicle/fields/field_config.h"
#include <cuda_runtime.h>

namespace permutation {

using namespace field_config;

/**
 * Compute rotation index with proper wrapping
 */
__device__ __forceinline__ 
int get_rotation_idx(int idx, int rotation, int rot_scale, int isize) {
    int result = idx + (rotation * rot_scale);
    result = result % isize;
    if (result < 0) result += isize;
    return result;
}

/**
 * Get column value from advice/fixed/instance arrays
 * column_type: 0=fixed, 1=advice, 2=instance
 */
template <typename S>
__device__ __forceinline__
S get_column_value(
    const S* fixed_cosets,
    const S* advice_cosets,
    const S* instance_cosets,
    const int* column_types,
    const int* column_indices,
    int column_id,
    int idx,
    int num_fixed,
    int num_advice,
    int num_instance,
    int extended_len
) {
    int col_type = column_types[column_id];
    int col_idx = column_indices[column_id];
    
    if (col_type == 0) {
        // Fixed
        return fixed_cosets[col_idx * extended_len + idx];
    } else if (col_type == 1) {
        // Advice
        return advice_cosets[col_idx * extended_len + idx];
    } else {
        // Instance
        return instance_cosets[col_idx * extended_len + idx];
    }
}

/**
 * Main permutation constraint evaluation kernel
 */
template <typename S>
__global__ void permutation_constraint_kernel(
    const S* const* permutation_products_ptr,
    const S* fixed_cosets,
    const S* advice_cosets,
    const S* instance_cosets,
    const S* const* perm_cosets_ptr,
    const S* l0,
    const S* l_last,
    const S* l_active_row,
    const int* column_types,
    const int* column_indices,
    const S* beta,
    const S* gamma,
    const S* y,
    const S* delta_start,
    const S* extended_omega,
    S* values,
    uint32_t extended_len,
    uint32_t num_sets,
    uint32_t chunk_len,
    uint32_t num_fixed,
    uint32_t num_advice,
    uint32_t num_instance,
    uint32_t rot_scale,
    int32_t isize,
    int32_t blinding_factors
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= extended_len) return;
    
    S beta_val = *beta;
    S gamma_val = *gamma;
    S y_val = *y;
    S delta_start_val = *delta_start;
    S omega_val = *extended_omega;
    S one = S::one();
    
    S result = values[idx];
    
    int last_rotation = -((blinding_factors + 1));
    int r_next = get_rotation_idx(idx, 1, rot_scale, isize);
    int r_last = get_rotation_idx(idx, last_rotation, rot_scale, isize);
    
    // Boundary constraint 1
    S z_first = permutation_products_ptr[0][idx];
    S constraint_1 = (one - z_first) * l0[idx];
    result = result * y_val + constraint_1;
    
    // Boundary constraint 2
    S z_last = permutation_products_ptr[num_sets - 1][idx];
    S z_last_sq = z_last * z_last;
    S constraint_2 = (z_last_sq - z_last) * l_last[idx];
    result = result * y_val + constraint_2;
    
    // Set chaining
    for (int set_idx = 1; set_idx < num_sets; set_idx++) {
        S z_curr = permutation_products_ptr[set_idx][idx];
        S z_prev_last = permutation_products_ptr[set_idx - 1][r_last];
        S constraint_chain = (z_curr - z_prev_last) * l0[idx];
        result = result * y_val + constraint_chain;
    }
    
    // Compute beta_term = beta * omega^idx
    S omega_power = one;
    S temp_omega = omega_val;
    int temp_idx = idx;
    while (temp_idx > 0) {
        if (temp_idx & 1) {
            omega_power = omega_power * temp_omega;
        }
        temp_omega = temp_omega * temp_omega;
        temp_idx >>= 1;
    }
    
    S beta_term = beta_val * omega_power;
    S current_delta = delta_start_val * omega_power;
    
    // DELTA constant for BN254 = 0x09 (multiplicative subgroup generator)
    S delta_const = S::from(9);
    
    for (int set_idx = 0; set_idx < num_sets; set_idx++) {
        const S* z_coset = permutation_products_ptr[set_idx];
        
        // Left side
        S left = z_coset[r_next];
        for (int col = 0; col < chunk_len; col++) {
            int col_global = set_idx * chunk_len + col;
            if (col_global >= num_fixed + num_advice + num_instance) break;
            
            S p_val = get_column_value<S>(
                fixed_cosets, advice_cosets, instance_cosets,
                column_types, column_indices,
                col_global, idx,
                num_fixed, num_advice, num_instance,
                extended_len
            );
            
            S s_val = perm_cosets_ptr[set_idx * chunk_len + col][idx];
            S term = p_val + beta_val * s_val + gamma_val;
            left = left * term;
        }
        
        // Right side
        S right = z_coset[idx];
        S delta_power = current_delta;
        for (int col = 0; col < chunk_len; col++) {
            int col_global = set_idx * chunk_len + col;
            if (col_global >= num_fixed + num_advice + num_instance) break;
            
            S p_val = get_column_value<S>(
                fixed_cosets, advice_cosets, instance_cosets,
                column_types, column_indices,
                col_global, idx,
                num_fixed, num_advice, num_instance,
                extended_len
            );
            
            S term = p_val + delta_power + gamma_val;
            right = right * term;
            delta_power = delta_power * delta_const;
        }
        
        S constraint = (left - right) * l_active_row[idx];
        result = result * y_val + constraint;
        current_delta = current_delta * delta_const;
    }
    
    values[idx] = result;
}

template <typename S>
cudaError_t permutation_evaluation_cuda(
    const S* const* d_permutation_products,
    const S* d_fixed_cosets,
    const S* d_advice_cosets,
    const S* d_instance_cosets,
    const S* const* d_perm_cosets,
    const S* d_l0,
    const S* d_l_last,
    const S* d_l_active_row,
    const int* d_column_types,
    const int* d_column_indices,
    const S* d_beta,
    const S* d_gamma,
    const S* d_y,
    const S* d_delta_start,
    const S* d_extended_omega,
    S* d_values,
    uint32_t extended_len,
    uint32_t num_sets,
    uint32_t chunk_len,
    uint32_t num_fixed,
    uint32_t num_advice,
    uint32_t num_instance,
    uint32_t rot_scale,
    int32_t isize,
    int32_t blinding_factors,
    cudaStream_t stream
) {
    const int block_size = 256;
    const int num_blocks = (extended_len + block_size - 1) / block_size;
    
    permutation_constraint_kernel<S><<<num_blocks, block_size, 0, stream>>>(
        d_permutation_products,
        d_fixed_cosets,
        d_advice_cosets,
        d_instance_cosets,
        d_perm_cosets,
        d_l0,
        d_l_last,
        d_l_active_row,
        d_column_types,
        d_column_indices,
        d_beta,
        d_gamma,
        d_y,
        d_delta_start,
        d_extended_omega,
        d_values,
        extended_len,
        num_sets,
        chunk_len,
        num_fixed,
        num_advice,
        num_instance,
        rot_scale,
        isize,
        blinding_factors
    );
    
    return cudaGetLastError();
}

template cudaError_t permutation_evaluation_cuda<scalar_t>(
    const scalar_t* const*,
    const scalar_t*, const scalar_t*, const scalar_t*,
    const scalar_t* const*,
    const scalar_t*, const scalar_t*, const scalar_t*,
    const int*, const int*,
    const scalar_t*, const scalar_t*, const scalar_t*,
    const scalar_t*, const scalar_t*,
    scalar_t*,
    uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t,
    uint32_t, int32_t, int32_t,
    cudaStream_t
);

} // namespace permutation

namespace icicle {

  using namespace field_config;

  eIcicleError permutationEvaluationImpl(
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
    const PermutationConfig* config)
  {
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
        return eIcicleError::UNKNOWN_ERROR;
    }
    
    if (!config->is_async && stream) {
        cudaStreamSynchronize(stream);
    }
    
    return eIcicleError::SUCCESS;
  }

} // namespace icicle

