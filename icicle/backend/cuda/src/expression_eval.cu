#include "expression_eval.cuh"
#include <cooperative_groups.h>
#include "icicle/fields/field_config.h"
#include "icicle/expression_eval.h"
#include "icicle/backend/expression_eval_backend.h"
#include "icicle/device.h"

using namespace field_config;

namespace icicle {
namespace expression_eval {

/**
 * Get rotation index: ((idx + rot * rot_scale) % isize)
 */
__device__ __forceinline__
int get_rotation_idx(int idx, int rot, int rot_scale, int isize) {
    int result = idx + (rot * rot_scale);
    // Modulo operation that handles negative numbers correctly
    result = result % isize;
    if (result < 0) result += isize;
    return result;
}

/**
 * Get column value with rotation
 */
template <typename S>
__device__ __forceinline__
S get_column_value_with_rotation(
    const S* column_data,
    int column_len,
    int idx,
    int rotation,
    int rot_scale,
    int isize
) {
    int rot_idx = get_rotation_idx(idx, rotation, rot_scale, isize);
    return column_data[rot_idx];
}

/**
 * Expression evaluation kernel for regular domain (not extended domain)
 * 
 * This kernel evaluates a calculation graph (from GraphEvaluator) on the regular domain.
 * Unlike gate_evaluation which works on extended domain, this works on the prover's
 * regular domain (Lagrange or Coefficient basis).
 */
template <typename S>
__global__ void expression_eval_kernel(
    const S* const* fixed_columns,
    const S* const* advice_columns,
    const S* const* instance_columns,
    const S* constants,
    const S* challenges,
    const int* rotations,
    const uint8_t* calculations,
    const uint32_t* targets,
    const uint8_t* value_types,
    const uint32_t* value_indices,
    S* results,
    uint32_t domain_size,
    uint32_t column_len,  // Length of each column
    uint32_t num_fixed,
    uint32_t num_advice,
    uint32_t num_instance,
    uint32_t num_constants,
    uint32_t num_challenges,
    uint32_t num_rotations,
    uint32_t num_calculations,
    uint32_t num_intermediates,
    int32_t rot_scale,
    int32_t isize
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= domain_size) return;
    
    // Debug: print first thread info
    if (idx == 0) {
        printf("[KERNEL] Thread 0: num_fixed=%u, num_advice=%u, num_instance=%u, num_rotations=%u, num_calcs=%u\n",
               num_fixed, num_advice, num_instance, num_rotations, num_calculations);
        printf("[KERNEL] Thread 0: num_constants=%u, num_challenges=%u, num_intermediates=%u\n",
               num_constants, num_challenges, num_intermediates);
        printf("[KERNEL] Thread 0: column_len=%u, domain_size=%u, rot_scale=%d, isize=%d\n",
               column_len, domain_size, rot_scale, isize);
    }
    
    // Use dynamically allocated local array for intermediates (stored in local/register memory)
    // Note: Maximum intermediates is typically < 100, so this is safe
    S intermediates[256];  // Max intermediates allowed
    if (num_intermediates > 256) return;  // Safety check
    
    // Initialize intermediates to zero
    for (int i = 0; i < num_intermediates; i++) {
        intermediates[i] = S::zero();
    }
    
    // Cached rotation indices (use local memory)
    int rotation_indices[64];  // Max rotations allowed
    if (num_rotations > 64) return;  // Safety check
    
    for (int i = 0; i < num_rotations; i++) {
        rotation_indices[i] = get_rotation_idx(idx, rotations[i], rot_scale, isize);
    }
    
    // Execute calculations
    for (int calc_idx = 0; calc_idx < num_calculations; calc_idx++) {
        uint8_t calc_type = calculations[calc_idx];
        uint32_t target = targets[calc_idx];
        
        // Debug first thread
        if (idx == 0) {
            printf("[KERNEL CALC %d] calc_type=%u, target=%u\n", calc_idx, calc_type, target);
        }
        
        // Get operand values based on value_type
        auto get_value = [&](int operand_idx) -> S {
            uint8_t vtype = value_types[calc_idx * 2 + operand_idx];
            // Note: value_indices stores TWO u32 values per operand (idx0, idx1)
            int base_idx = (calc_idx * 2 + operand_idx) * 2;
            uint32_t idx0 = value_indices[base_idx];
            uint32_t idx1 = value_indices[base_idx + 1];
            
            if (idx == 0) {
                printf("[KERNEL CALC %d OP %d] vtype=%u, idx0=%u, idx1=%u\n", 
                       calc_idx, operand_idx, vtype, idx0, idx1);
            }
            
            switch (vtype) {
                case 0: // Constant
                    if (idx0 >= num_constants) return S::zero();
                    return constants[idx0];
                case 1: // Intermediate
                    if (idx0 >= num_intermediates) return S::zero();
                    return intermediates[idx0];
                case 2: // Fixed - idx0=column, idx1=rotation
                    if (idx0 >= num_fixed || idx1 >= num_rotations) return S::zero();
                    {
                        int rot_idx = rotation_indices[idx1];
                        if (rot_idx < 0 || rot_idx >= column_len) return S::zero();
                        return fixed_columns[idx0][rot_idx];
                    }
                case 3: // Advice - idx0=column, idx1=rotation
                    if (idx0 >= num_advice || idx1 >= num_rotations) return S::zero();
                    {
                        int rot_idx = rotation_indices[idx1];
                        if (rot_idx < 0 || rot_idx >= column_len) return S::zero();
                        return advice_columns[idx0][rot_idx];
                    }
                case 4: // Instance - idx0=column, idx1=rotation
                    if (idx0 >= num_instance || idx1 >= num_rotations) return S::zero();
                    {
                        int rot_idx = rotation_indices[idx1];
                        if (rot_idx < 0 || rot_idx >= column_len) return S::zero();
                        return instance_columns[idx0][rot_idx];
                    }
                case 5: // Challenge
                    if (idx0 >= num_challenges) return S::zero();
                    return challenges[idx0];
                default:
                    return S::zero();
            }
        };
        
        // Execute calculation
        // NOTE: Must match Rust encoding from create_calculation_data():
        // Add=0, Sub=1, Mul=2, Square=3, Double=4, Negate=5, Horner=6, Store=7
        S result_value;
        switch (calc_type) {
            case 0: // Add
                result_value = get_value(0) + get_value(1);
                break;
            case 1: // Sub
                result_value = get_value(0) - get_value(1);
                break;
            case 2: // Mul
                result_value = get_value(0) * get_value(1);
                break;
            case 3: // Square
                {
                    S val = get_value(0);
                    result_value = val * val;
                }
                break;
            case 4: // Double
                {
                    S val = get_value(0);
                    result_value = val + val;
                }
                break;
            case 5: // Negate
                result_value = S::zero() - get_value(0);
                break;
            case 6: // Horner (not implemented for simple expressions)
                result_value = S::zero();
                break;
            case 7: // Store
                result_value = get_value(0);
                break;
            default:
                result_value = S::zero();
        }
        
        intermediates[target] = result_value;
        
        // Debug: print result for first thread
        if (idx == 0 && calc_idx < 5) {
            // Print first 4 bytes of the result in little-endian format
            uint32_t* result_bytes = (uint32_t*)&result_value;
            printf("[KERNEL CALC %d] result[0]=%u (stored in intermediate[%u])\n", 
                   calc_idx, result_bytes[0], target);
        }
    }
    
    // The final result is the last intermediate value
    if (num_calculations > 0) {
        uint32_t final_target = targets[num_calculations - 1];
        results[idx] = intermediates[final_target];
        
        // Debug: print what we're writing to results for first few threads
        if (idx < 5) {
            uint32_t* result_bytes = (uint32_t*)&results[idx];
            printf("[KERNEL] Thread %d: Writing results[%d] = intermediate[%u], result[0]=%u\n", 
                   idx, idx, final_target, result_bytes[0]);
        }
    } else {
        results[idx] = S::zero();
    }
}

/**
 * CUDA backend wrapper for expression evaluation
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
    uint32_t column_len,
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
) {
    const int block_size = 256;
    const int num_blocks = (domain_size + block_size - 1) / block_size;
    
    expression_eval_kernel<S><<<num_blocks, block_size, 0, stream>>>(
        d_fixed_columns,
        d_advice_columns,
        d_instance_columns,
        d_constants,
        d_challenges,
        d_rotations,
        d_calculations,
        d_targets,
        d_value_types,
        d_value_indices,
        d_results,
        domain_size,
        column_len,
        num_fixed,
        num_advice,
        num_instance,
        num_constants,
        num_challenges,
        num_rotations,
        num_calculations,
        num_intermediates,
        rot_scale,
        isize
    );
    
    return cudaGetLastError();
}

// Template instantiation for BN254 scalar field
template cudaError_t expression_evaluation_cuda<scalar_t>(
    const scalar_t* const*,
    const scalar_t* const*,
    const scalar_t* const*,
    const scalar_t*,
    const scalar_t*,
    const int*,
    const uint8_t*,
    const uint32_t*,
    const uint8_t*,
    const uint32_t*,
    scalar_t*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t,
    int32_t, int32_t,
    cudaStream_t
);

} // namespace expression_eval

namespace {
  using namespace field_config;

  template <typename S = scalar_t>
  eIcicleError expression_evaluation_cuda(
    const Device& device,
    const ExpressionEvalData<S>& eval_data,
    const ExpressionEvalConfig& config,
    S* results)
  {
    printf("[CUDA EXPR] Entry: domain_size=%u, num_calcs=%u, num_intermediates=%u\n",
           eval_data.domain_size, eval_data.num_calculations, eval_data.num_intermediates);
    
    cudaStream_t stream = config.stream 
        ? static_cast<cudaStream_t>(config.stream) 
        : nullptr;
    
    printf("[CUDA EXPR] About to launch kernel\n");
    
    cudaError_t err = expression_eval::expression_evaluation_cuda<S>(
        reinterpret_cast<const S* const*>(eval_data.fixed_columns),
        reinterpret_cast<const S* const*>(eval_data.advice_columns),
        reinterpret_cast<const S* const*>(eval_data.instance_columns),
        eval_data.constants,
        eval_data.challenges,
        eval_data.rotations,
        eval_data.calculations,
        eval_data.targets,
        eval_data.value_types,
        eval_data.value_indices,
        results,
        eval_data.domain_size,
        eval_data.column_len,
        eval_data.num_fixed,
        eval_data.num_advice,
        eval_data.num_instance,
        eval_data.num_constants,
        eval_data.num_challenges,
        eval_data.num_rotations,
        eval_data.num_calculations,
        eval_data.num_intermediates,
        eval_data.rot_scale,
        eval_data.isize,
        stream
    );
    
    printf("[CUDA EXPR] Kernel launch result: %s\n", cudaGetErrorString(err));
    
    if (err != cudaSuccess) {
        printf("[CUDA EXPR] ERROR: Kernel launch failed: %s\n", cudaGetErrorString(err));
        return eIcicleError::UNKNOWN_ERROR;
    }
    
    if (!config.is_async && stream == nullptr) {
        printf("[CUDA EXPR] Synchronizing device...\n");
        cudaError_t sync_err = cudaDeviceSynchronize();
        printf("[CUDA EXPR] Synchronize result: %s\n", cudaGetErrorString(sync_err));
        if (sync_err != cudaSuccess) {
            return eIcicleError::UNKNOWN_ERROR;
        }
    }
    
    printf("[CUDA EXPR] Success!\n");
    return eIcicleError::SUCCESS;
  }

  static eIcicleError expression_evaluation_cuda_backend(
    const Device& device,
    const ExpressionEvalData<scalar_t>& eval_data,
    const ExpressionEvalConfig& config,
    scalar_t* results)
  {
    return expression_evaluation_cuda<scalar_t>(device, eval_data, config, results);
  }

  REGISTER_EXPRESSION_EVALUATION_BACKEND("CUDA", expression_evaluation_cuda_backend);

} // namespace

} // namespace icicle

