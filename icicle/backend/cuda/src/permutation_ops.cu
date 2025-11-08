#include "permutation_ops.cuh"
#include "icicle/backend/permutation_ops_backend.h"
#include "icicle/fields/field_config.h"
#include "icicle/device.h"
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
    const S* delta_const,
    const S* extended_omega,
    S* values,
    uint32_t extended_len,
    uint32_t num_sets,
    uint32_t chunk_len,
    uint32_t num_perm_cosets,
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
    S delta_const_val = *delta_const;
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
    
    S beta_term = omega_power;  // Just omega^idx, like CPU
    
    // Use the DELTA constant passed from Rust (matches Halo2's DELTA)
    
    // Initialize current_delta ONCE per index (not per set!)
    // This matches CPU: let mut current_delta = delta_start * beta_term;
    S current_delta = delta_start_val * beta_term;
    
    for (int set_idx = 0; set_idx < num_sets; set_idx++) {
        const S* z_coset = permutation_products_ptr[set_idx];
        
        // Left side
        S left = z_coset[r_next];
        for (int col = 0; col < chunk_len; col++) {
            int col_global = set_idx * chunk_len + col;
            // Check BOTH column bounds AND perm_cosets bounds
            if (col_global >= num_fixed + num_advice + num_instance) break;
            
            // Access permutation coset - note: indexed sequentially, not by set
            int perm_idx = set_idx * chunk_len + col;
            if (perm_idx >= num_perm_cosets) break;  // Bounds check!
            
            S p_val = get_column_value<S>(
                fixed_cosets, advice_cosets, instance_cosets,
                column_types, column_indices,
                col_global, idx,
                num_fixed, num_advice, num_instance,
                extended_len
            );
            
            S s_val = perm_cosets_ptr[perm_idx][idx];
            S term = p_val + beta_val * s_val + gamma_val;
            left = left * term;
        }
        
        // Right side: uses current_delta which accumulates across sets
        S right = z_coset[idx];
        for (int col = 0; col < chunk_len; col++) {
            int col_global = set_idx * chunk_len + col;
            // CRITICAL: Must have SAME bounds checks as left loop to match CPU .zip() behavior
            if (col_global >= num_fixed + num_advice + num_instance) break;
            
            // Also check perm_cosets bounds (same as left loop!)
            int perm_idx = set_idx * chunk_len + col;
            if (perm_idx >= num_perm_cosets) break;
            
            S p_val = get_column_value<S>(
                fixed_cosets, advice_cosets, instance_cosets,
                column_types, column_indices,
                col_global, idx,
                num_fixed, num_advice, num_instance,
                extended_len
            );
            
            S term = p_val + current_delta + gamma_val;
            right = right * term;
            // IMPORTANT: Accumulate current_delta across ALL columns in ALL sets
            // This matches CPU: current_delta *= &C::Scalar::DELTA;
            current_delta = current_delta * delta_const_val;
        }
        
        S constraint = (left - right) * l_active_row[idx];
        result = result * y_val + constraint;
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
    const S* d_delta_const,
    const S* d_extended_omega,
    S* d_values,
    uint32_t extended_len,
    uint32_t num_sets,
    uint32_t chunk_len,
    uint32_t num_perm_cosets,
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
    
    // printf("[CUDA KERNEL] Launching with %d blocks, %d threads, stream=%p\n", num_blocks, block_size, stream);
    // printf("[CUDA KERNEL] num_perm_cosets=%u (bounds check enabled)\n", num_perm_cosets);
    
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
        d_delta_const,
        d_extended_omega,
        d_values,
        extended_len,
        num_sets,
        chunk_len,
        num_perm_cosets,
        num_fixed,
        num_advice,
        num_instance,
        rot_scale,
        isize,
        blinding_factors
    );
    
    cudaError_t err = cudaGetLastError();
    // printf("[CUDA KERNEL] Launch error check: %s\n", cudaGetErrorString(err));
    
    return err;
}

template cudaError_t permutation_evaluation_cuda<scalar_t>(
    const scalar_t* const*,
    const scalar_t*, const scalar_t*, const scalar_t*,
    const scalar_t* const*,
    const scalar_t*, const scalar_t*, const scalar_t*,
    const int*, const int*,
    const scalar_t*,     const scalar_t*, const scalar_t*,
    const scalar_t*, const scalar_t*, const scalar_t*,
    scalar_t*,
    uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t,
    uint32_t, int32_t, int32_t,
    cudaStream_t
);

template <typename S>
__global__ void permutation_denominator_kernel(
    S* modified,
    const S* column,
    const S* permuted,
    S beta,
    S gamma,
    uint32_t len)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }
    S term = beta * permuted[idx] + gamma + column[idx];
    modified[idx] = modified[idx] * term;
}

template <typename S>
cudaError_t permutation_denominator_accumulate_cuda(
    S* d_modified,
    const S* d_column,
    const S* d_permuted,
    S beta,
    S gamma,
    uint32_t len,
    cudaStream_t stream)
{
    const int block_size = 256;
    const int num_blocks = (len + block_size - 1) / block_size;

    permutation_denominator_kernel<S><<<num_blocks, block_size, 0, stream>>>(
        d_modified,
        d_column,
        d_permuted,
        beta,
        gamma,
        len
    );

    return cudaGetLastError();
}

template cudaError_t permutation_denominator_accumulate_cuda<scalar_t>(
    scalar_t*,
    const scalar_t*,
    const scalar_t*,
    scalar_t,
    scalar_t,
    uint32_t,
    cudaStream_t
);

template <typename E>
__global__ void permutation_numerator_kernel(
    E* modified,
    const E* column,
    E beta,
    E gamma,
    E delta_base,
    E omega,
    uint32_t len)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len) {
        return;
    }

    E omega_power = E::one();
    E omega_acc = omega;
    uint32_t exp = idx;
    while (exp > 0) {
        if (exp & 1) {
            omega_power = omega_power * omega_acc;
        }
        omega_acc = omega_acc * omega_acc;
        exp >>= 1;
    }

    E delta = delta_base * omega_power;
    E term = delta * beta + gamma + column[idx];
    modified[idx] = modified[idx] * term;
}

template <typename E>
__global__ void permutation_prefix_product_kernel(
    const E* fractions,
    E* output,
    E last_z,
    uint32_t len)
{
    if (len == 0) {
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        E acc = last_z;
        output[0] = acc;
        for (uint32_t i = 1; i < len; ++i) {
            acc = acc * fractions[i - 1];
            output[i] = acc;
        }
    }
}

template <typename S>
cudaError_t permutation_numerator_accumulate_cuda(
    S* d_modified,
    const S* d_column,
    S beta,
    S gamma,
    S delta_base,
    S omega,
    uint32_t len,
    cudaStream_t stream)
{
    const int block_size = 256;
    const int num_blocks = (len + block_size - 1) / block_size;

    permutation_numerator_kernel<S><<<num_blocks, block_size, 0, stream>>>(
        d_modified,
        d_column,
        beta,
        gamma,
        delta_base,
        omega,
        len
    );

    return cudaGetLastError();
}

template <typename E>
cudaError_t permutation_numerator_accumulate_cuda(
    E* modified,
    const E* column,
    E beta,
    E gamma,
    E delta_base,
    E omega,
    uint32_t len,
    cudaStream_t stream)
{
    const int block_size = 256;
    const int num_blocks = (len + block_size - 1) / block_size;

    permutation_numerator_kernel<E><<<num_blocks, block_size, 0, stream>>>(
        modified,
        column,
        beta,
        gamma,
        delta_base,
        omega,
        len
    );

    return cudaGetLastError();
}

template <typename E>
cudaError_t permutation_prefix_product_cuda(
    const E* fractions,
    E* output,
    E last_z,
    uint32_t len,
    cudaStream_t stream)
{
    permutation_prefix_product_kernel<E><<<1, 1, 0, stream>>>(
        fractions,
        output,
        last_z,
        len
    );

    return cudaGetLastError();
}

template cudaError_t permutation_prefix_product_cuda<scalar_t>(
    const scalar_t*,
    scalar_t*,
    scalar_t,
    uint32_t,
    cudaStream_t
);
 
} // namespace permutation

namespace icicle {

  using namespace field_config;

  template <typename S = scalar_t>
  eIcicleError permutation_evaluation_cuda(
    const Device& device,
    const PermutationData<S>& perm_data,
    const PermutationConfig& config,
    S* results)
  {
    // printf("[CUDA PERM] Entry: is_async=%d, stream=%p\n", config.is_async, config.stream);
    
    cudaStream_t stream = config.stream 
        ? static_cast<cudaStream_t>(config.stream) 
        : nullptr;
    
    // printf("[CUDA PERM] Converted stream: %p\n", stream);
    // printf("[CUDA PERM] About to launch kernel: extended_len=%u, num_sets=%u\n", 
    //        perm_data.extended_len, perm_data.num_sets);
    
    cudaError_t err = permutation::permutation_evaluation_cuda<S>(
        reinterpret_cast<const S* const*>(perm_data.permutation_products),
        perm_data.fixed_cosets,
        perm_data.advice_cosets,
        perm_data.instance_cosets,
        reinterpret_cast<const S* const*>(perm_data.perm_cosets),
        perm_data.l0,
        perm_data.l_last,
        perm_data.l_active_row,
        perm_data.column_types,
        perm_data.column_indices,
        perm_data.beta,
        perm_data.gamma,
        perm_data.y,
        perm_data.delta_start,
        perm_data.delta_const,
        perm_data.extended_omega,
        results,
        perm_data.extended_len,
        perm_data.num_sets,
        perm_data.chunk_len,
        perm_data.num_perm_cosets,
        perm_data.num_fixed,
        perm_data.num_advice,
        perm_data.num_instance,
        perm_data.rot_scale,
        perm_data.isize,
        perm_data.blinding_factors,
        stream
    );
    
    // printf("[CUDA PERM] Kernel launched, error: %s\n", cudaGetErrorString(err));
    
    if (err != cudaSuccess) {
        // printf("[CUDA PERM] ERROR: Kernel launch failed: %s\n", cudaGetErrorString(err));
        return eIcicleError::UNKNOWN_ERROR;
    }
    
    // Synchronize if not async - IMPORTANT: default stream (nullptr) still needs sync!
    // printf("[CUDA PERM] About to sync: is_async=%d, stream=%p\n", config.is_async, stream);
    
    if (!config.is_async) {
        if (stream) {
            // printf("[CUDA PERM] Calling cudaStreamSynchronize on stream %p\n", stream);
            cudaError_t sync_err = cudaStreamSynchronize(stream);
            // printf("[CUDA PERM] cudaStreamSynchronize result: %s\n", cudaGetErrorString(sync_err));
            if (sync_err != cudaSuccess) {
                // printf("[CUDA PERM] ERROR: Stream sync failed: %s\n", cudaGetErrorString(sync_err));
                return eIcicleError::UNKNOWN_ERROR;
            }
        } else {
            // printf("[CUDA PERM] Calling cudaDeviceSynchronize (null stream)\n");
            cudaError_t sync_err = cudaDeviceSynchronize();
            // printf("[CUDA PERM] cudaDeviceSynchronize result: %s\n", cudaGetErrorString(sync_err));
            if (sync_err != cudaSuccess) {
                // printf("[CUDA PERM] ERROR: Device sync failed: %s\n", cudaGetErrorString(sync_err));
                return eIcicleError::UNKNOWN_ERROR;
            }
        }
    } else {
        // printf("[CUDA PERM] Skipping sync (async mode)\n");
    }
    
    // printf("[CUDA PERM] Exiting successfully\n");
    
    return eIcicleError::SUCCESS;
  }

/************************************ REGISTRATION ************************************/

// Explicit function for registration
static eIcicleError permutation_evaluation_cuda_backend(
    const Device& device,
    const PermutationData<scalar_t>& perm_data,
    const PermutationConfig& config,
    scalar_t* results)
{
    return permutation_evaluation_cuda<scalar_t>(device, perm_data, config, results);
}

REGISTER_PERMUTATION_EVALUATION_BACKEND("CUDA", permutation_evaluation_cuda_backend);

  template <typename S = scalar_t>
  eIcicleError permutation_denominator_accumulate_cuda(
    const Device& device,
    S* modified,
    const S* column,
    const S* permuted,
    uint32_t len,
    S beta,
    S gamma,
    const PermutationConfig& config)
  {
    cudaStream_t stream = config.stream
        ? static_cast<cudaStream_t>(config.stream)
        : nullptr;

    cudaError_t err = permutation::permutation_denominator_accumulate_cuda<S>(
      modified,
      column,
      permuted,
      beta,
      gamma,
      len,
      stream
    );

    if (err != cudaSuccess) {
      return eIcicleError::UNKNOWN_ERROR;
    }

    if (!config.is_async) {
      if (stream) {
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
          return eIcicleError::UNKNOWN_ERROR;
        }
      } else {
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
          return eIcicleError::UNKNOWN_ERROR;
        }
      }
    }

    return eIcicleError::SUCCESS;
  }

  static eIcicleError permutation_denominator_accumulate_cuda_backend(
    const Device& device,
    scalar_t* modified,
    const scalar_t* column,
    const scalar_t* permuted,
    uint32_t len,
    scalar_t beta,
    scalar_t gamma,
    const PermutationConfig& config)
  {
    return permutation_denominator_accumulate_cuda<scalar_t>(
      device,
      modified,
      column,
      permuted,
      len,
      beta,
      gamma,
      config
    );
  }

REGISTER_PERMUTATION_DENOMINATOR_BACKEND("CUDA", permutation_denominator_accumulate_cuda_backend);

  template <typename S = scalar_t>
  eIcicleError permutation_numerator_accumulate_cuda(
    const Device& device,
    S* modified,
    const S* column,
    uint32_t len,
    S beta,
    S gamma,
    S delta_base,
    S omega,
    const PermutationConfig& config)
  {
    cudaStream_t stream = config.stream
        ? static_cast<cudaStream_t>(config.stream)
        : nullptr;

    cudaError_t err = permutation::permutation_numerator_accumulate_cuda<S>(
      modified,
      column,
      beta,
      gamma,
      delta_base,
      omega,
      len,
      stream
    );

    if (err != cudaSuccess) {
      return eIcicleError::UNKNOWN_ERROR;
    }

    if (!config.is_async) {
      if (stream) {
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
          return eIcicleError::UNKNOWN_ERROR;
        }
      } else {
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
          return eIcicleError::UNKNOWN_ERROR;
        }
      }
    }

    return eIcicleError::SUCCESS;
  }

  static eIcicleError permutation_numerator_accumulate_cuda_backend(
    const Device& device,
    scalar_t* modified,
    const scalar_t* column,
    uint32_t len,
    scalar_t beta,
    scalar_t gamma,
    scalar_t delta_base,
    scalar_t omega,
    const PermutationConfig& config)
  {
    return permutation_numerator_accumulate_cuda<scalar_t>(
      device,
      modified,
      column,
      len,
      beta,
      gamma,
      delta_base,
      omega,
      config
    );
  }

REGISTER_PERMUTATION_NUMERATOR_BACKEND("CUDA", permutation_numerator_accumulate_cuda_backend);

  template <typename S = scalar_t>
  eIcicleError permutation_prefix_product_cuda(
    const Device& device,
    const S* fractions,
    S* output,
    uint32_t len,
    S last_z,
    const PermutationConfig& config)
  {
    cudaStream_t stream = config.stream
        ? static_cast<cudaStream_t>(config.stream)
        : nullptr;

    cudaError_t err = permutation::permutation_prefix_product_cuda<S>(
      fractions,
      output,
      last_z,
      len,
      stream
    );

    if (err != cudaSuccess) {
      return eIcicleError::UNKNOWN_ERROR;
    }

    if (!config.is_async) {
      if (stream) {
        cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
          return eIcicleError::UNKNOWN_ERROR;
        }
      } else {
        cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
          return eIcicleError::UNKNOWN_ERROR;
        }
      }
    }

    return eIcicleError::SUCCESS;
  }

  static eIcicleError permutation_prefix_product_cuda_backend(
    const Device& device,
    const scalar_t* fractions,
    scalar_t* output,
    uint32_t len,
    scalar_t last_z,
    const PermutationConfig& config)
  {
    return permutation_prefix_product_cuda<scalar_t>(
      device,
      fractions,
      output,
      len,
      last_z,
      config
    );
  }

REGISTER_PERMUTATION_PREFIX_BACKEND("CUDA", permutation_prefix_product_cuda_backend);

} // namespace icicle

