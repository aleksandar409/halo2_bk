#include <cuda.h>
#include <cub/cub.cuh>
#include <stdexcept>
#include <thrust/device_vector.h>

#include "icicle/errors.h"
#include "icicle/backend/gate_ops_backend.h"
#include "gpu-utils/error_handler.h"
#include "error_translation.h"
#include "gpu-utils/utils.h"

#include "icicle/fields/field_config.h"
using namespace field_config;

#define MAX_THREADS_PER_BLOCK 256

/*============================== Generic Gate Operation Template ==============================*/

template <typename E, void (*Kernel)(const E*, uint32_t, uint32_t, const E*, uint32_t, uint32_t, const E*, uint32_t, uint32_t, const E*, uint32_t, const E*, const E*, const E*, const E*, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, const E*, uint32_t, const int32_t*, uint32_t, const E*, bool, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*, uint32_t, E*)>
cudaError_t gate_op(
    const E* fixed, uint32_t num_fixed_columns, uint32_t num_fixed_rows,
    const E* advice, uint32_t num_advice_columns, uint32_t num_advice_rows,
    const E* instance, uint32_t num_instance_columns, uint32_t num_instance_rows,
    const E* challenges, uint32_t num_challenges,
    const E* beta, const E* gamma, const E* theta, const E* y,
    const uint32_t* calc_types, const uint32_t* targets, const uint32_t* value_types, const uint32_t* value_indices,
    const E* constants, uint32_t num_constants,
    const int32_t* rotations, uint32_t num_rotations,
    const E* previous_value, bool is_prev_zero,
    uint32_t num_calculations, uint32_t num_intermediates,
    uint32_t num_elements, uint32_t rot_scale, uint32_t i_size,
    const uint32_t* horner_value_types, const uint32_t* horner_value_indices,
    const uint32_t* horner_offsets, const uint32_t* horner_sizes, uint32_t num_horner,
    const GateOpsConfig& config, E* result)
{
    CHK_INIT_IF_RETURN();

    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(config.stream);

    // Allocate device memory for inputs
    E* d_fixed = config.is_fixed_on_device ? 
        const_cast<E*>(fixed) : 
        const_cast<E*>(allocate_and_copy_to_device(fixed, num_fixed_columns * num_fixed_rows * sizeof(E), cuda_stream));
    
    E* d_advice = config.is_advice_on_device ? 
        const_cast<E*>(advice) : 
        const_cast<E*>(allocate_and_copy_to_device(advice, num_advice_columns * num_advice_rows * sizeof(E), cuda_stream));
    
    E* d_instance = config.is_instance_on_device ? 
        const_cast<E*>(instance) : 
        const_cast<E*>(allocate_and_copy_to_device(instance, num_instance_columns * num_instance_rows * sizeof(E), cuda_stream));
    
    E* d_challenges = config.is_challenges_on_device ? 
        const_cast<E*>(challenges) : 
        const_cast<E*>(allocate_and_copy_to_device(challenges, num_challenges * sizeof(E), cuda_stream));
    
    E* d_beta = const_cast<E*>(allocate_and_copy_to_device(beta, sizeof(E), cuda_stream));
    E* d_gamma = const_cast<E*>(allocate_and_copy_to_device(gamma, sizeof(E), cuda_stream));
    E* d_theta = const_cast<E*>(allocate_and_copy_to_device(theta, sizeof(E), cuda_stream));
    E* d_y = const_cast<E*>(allocate_and_copy_to_device(y, sizeof(E), cuda_stream));
    
    E* d_constants = config.is_constants_on_device ? 
        const_cast<E*>(constants) : 
        const_cast<E*>(allocate_and_copy_to_device(constants, num_constants * sizeof(E), cuda_stream));
    
    E* d_previous_value = config.is_previous_value_on_device ? 
        const_cast<E*>(previous_value) : 
        const_cast<E*>(allocate_and_copy_to_device(previous_value, num_elements * sizeof(E), cuda_stream));

    // Allocate device memory for integer arrays
    uint32_t* d_calc_types = const_cast<uint32_t*>(allocate_and_copy_to_device(calc_types, 
        num_calculations * sizeof(uint32_t), cuda_stream));
    uint32_t* d_targets = const_cast<uint32_t*>(allocate_and_copy_to_device(targets, 
        num_calculations * sizeof(uint32_t), cuda_stream));
    uint32_t* d_value_types = const_cast<uint32_t*>(allocate_and_copy_to_device(value_types, 
        num_calculations * 2 * sizeof(uint32_t), cuda_stream));
    uint32_t* d_value_indices = const_cast<uint32_t*>(allocate_and_copy_to_device(value_indices, 
        num_calculations * 4 * sizeof(uint32_t), cuda_stream));
    int32_t* d_rotations = config.is_rotations_on_device ? 
        const_cast<int32_t*>(rotations) : 
        const_cast<int32_t*>(allocate_and_copy_to_device(rotations, num_rotations * sizeof(int32_t), cuda_stream));
    
    uint32_t* d_horner_value_types = config.is_horners_on_device ? 
        const_cast<uint32_t*>(horner_value_types) : 
        const_cast<uint32_t*>(allocate_and_copy_to_device(horner_value_types, num_horner * sizeof(uint32_t), cuda_stream));
    uint32_t* d_horner_value_indices = config.is_horners_on_device ? 
        const_cast<uint32_t*>(horner_value_indices) : 
        const_cast<uint32_t*>(allocate_and_copy_to_device(horner_value_indices, num_horner * 2 * sizeof(uint32_t), cuda_stream));
    uint32_t* d_horner_offsets = config.is_horners_on_device ? 
        const_cast<uint32_t*>(horner_offsets) : 
        const_cast<uint32_t*>(allocate_and_copy_to_device(horner_offsets, num_calculations * sizeof(uint32_t), cuda_stream));
    uint32_t* d_horner_sizes = config.is_horners_on_device ? 
        const_cast<uint32_t*>(horner_sizes) : 
        const_cast<uint32_t*>(allocate_and_copy_to_device(horner_sizes, num_calculations * sizeof(uint32_t), cuda_stream));

    // Allocate device memory for result
    E* d_result = config.is_result_on_device ? result : 
        allocate_on_device<E>(num_elements * sizeof(E), cuda_stream);

    // BEST SOLUTION: Use thread-local memory (registers) instead of shared memory
    // This avoids all shared memory constraints and provides best performance
    uint64_t num_threads = MAX_THREADS_PER_BLOCK;  // Full 256 threads per block
    uint64_t num_blocks = (num_elements + num_threads - 1) / num_threads;
    
    // No shared memory needed - kernel uses local arrays
    Kernel<<<num_blocks, num_threads, 0, cuda_stream>>>(
        d_fixed, num_fixed_columns, num_fixed_rows,
        d_advice, num_advice_columns, num_advice_rows,
        d_instance, num_instance_columns, num_instance_rows,
        d_challenges, num_challenges,
        d_beta, d_gamma, d_theta, d_y,
        d_calc_types, d_targets, d_value_types, d_value_indices,
        d_constants, num_constants,
        d_rotations, num_rotations,
        d_previous_value, is_prev_zero,
        num_calculations, num_intermediates,
        num_elements, rot_scale, i_size,
        d_horner_value_types, d_horner_value_indices,
        d_horner_offsets, d_horner_sizes, num_horner,
        d_result
    );
    
    // Check for kernel launch errors immediately
    CHK_IF_RETURN(cudaGetLastError());

    // Copy result back to host if needed
    if (!config.is_result_on_device) {
        CHK_IF_RETURN(cudaMemcpyAsync(result, d_result, num_elements * sizeof(E), 
            cudaMemcpyDeviceToHost, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_result, cuda_stream));
    }

    // Clean up device memory
    if (!config.is_fixed_on_device) CHK_IF_RETURN(cudaFreeAsync(d_fixed, cuda_stream));
    if (!config.is_advice_on_device) CHK_IF_RETURN(cudaFreeAsync(d_advice, cuda_stream));
    if (!config.is_instance_on_device) CHK_IF_RETURN(cudaFreeAsync(d_instance, cuda_stream));
    if (!config.is_challenges_on_device) CHK_IF_RETURN(cudaFreeAsync(d_challenges, cuda_stream));
    if (!config.is_constants_on_device) CHK_IF_RETURN(cudaFreeAsync(d_constants, cuda_stream));
    if (!config.is_previous_value_on_device) CHK_IF_RETURN(cudaFreeAsync(d_previous_value, cuda_stream));
    if (!config.is_rotations_on_device) CHK_IF_RETURN(cudaFreeAsync(d_rotations, cuda_stream));
    if (!config.is_horners_on_device) {
        CHK_IF_RETURN(cudaFreeAsync(d_horner_value_types, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_horner_value_indices, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_horner_offsets, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_horner_sizes, cuda_stream));
    }
    
    CHK_IF_RETURN(cudaFreeAsync(d_beta, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_gamma, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_theta, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_y, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_calc_types, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_targets, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_value_types, cuda_stream));
    CHK_IF_RETURN(cudaFreeAsync(d_value_indices, cuda_stream));

    // Wait for stream to complete if not async
    if (!config.is_async) return CHK_STICKY(cudaStreamSynchronize(cuda_stream));

    return CHK_LAST();
}

template <typename E>
cudaError_t lookup_op(
    const E* table_values, uint32_t num_table_values,
    const E* inputs_prods, uint32_t num_inputs_prods,
    const E* inputs_inv_sums, uint32_t num_inputs_inv_sums,
    const E* phi_coset, uint32_t num_phi_coset,
    const E* m_coset, uint32_t num_m_coset,
    const E* l0, uint32_t num_l0,
    const E* l_last, uint32_t num_l_last,
    const E* l_active_row, uint32_t num_l_active_row,
    const E* y, const E* previous_value,
    uint32_t num_elements, uint32_t rot_scale, uint32_t i_size,
    E* result, const LookupConfig& config)
{
    CHK_INIT_IF_RETURN();

    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(config.stream);

    // Allocate device memory for inputs
    E* d_table_values = config.is_table_values_on_device ? 
        const_cast<E*>(table_values) : 
        const_cast<E*>(allocate_and_copy_to_device(table_values, num_table_values * sizeof(E), cuda_stream));
    
    E* d_inputs_prods = config.is_inputs_prods_on_device ? 
        const_cast<E*>(inputs_prods) : 
        const_cast<E*>(allocate_and_copy_to_device(inputs_prods, num_inputs_prods * sizeof(E), cuda_stream));
    
    E* d_inputs_inv_sums = config.is_inputs_inv_sums_on_device ? 
        const_cast<E*>(inputs_inv_sums) : 
        const_cast<E*>(allocate_and_copy_to_device(inputs_inv_sums, num_inputs_inv_sums * sizeof(E), cuda_stream));
    
    E* d_phi_coset = config.is_coset_on_device ? 
        const_cast<E*>(phi_coset) : 
        const_cast<E*>(allocate_and_copy_to_device(phi_coset, num_phi_coset * sizeof(E), cuda_stream));
    
    E* d_m_coset = config.is_coset_on_device ? 
        const_cast<E*>(m_coset) : 
        const_cast<E*>(allocate_and_copy_to_device(m_coset, num_m_coset * sizeof(E), cuda_stream));
    
    E* d_l0 = config.is_l_on_device ? 
        const_cast<E*>(l0) : 
        const_cast<E*>(allocate_and_copy_to_device(l0, num_l0 * sizeof(E), cuda_stream));
    
    E* d_l_last = config.is_l_on_device ? 
        const_cast<E*>(l_last) : 
        const_cast<E*>(allocate_and_copy_to_device(l_last, num_l_last * sizeof(E), cuda_stream));
    
    E* d_l_active_row = config.is_l_on_device ? 
        const_cast<E*>(l_active_row) : 
        const_cast<E*>(allocate_and_copy_to_device(l_active_row, num_l_active_row * sizeof(E), cuda_stream));
    
    E* d_y = config.is_y_on_device ? 
        const_cast<E*>(y) : 
        const_cast<E*>(allocate_and_copy_to_device(y, sizeof(E), cuda_stream));
    
    E* d_previous_value = config.is_previous_value_on_device ? 
        const_cast<E*>(previous_value) : 
        const_cast<E*>(allocate_and_copy_to_device(previous_value, num_elements * sizeof(E), cuda_stream));

    // Allocate device memory for result
    E* d_result = config.is_result_on_device ? result : 
        allocate_on_device<E>(num_elements * sizeof(E), cuda_stream);

    // Launch kernel
    uint64_t num_threads = MAX_THREADS_PER_BLOCK;
    uint64_t num_blocks = (num_elements + num_threads - 1) / num_threads;
    
    lookups_constraint_kernel<<<num_blocks, num_threads, 0, cuda_stream>>>(
        d_table_values, num_table_values,
        d_inputs_prods, num_inputs_prods,
        d_inputs_inv_sums, num_inputs_inv_sums,
        d_phi_coset, num_phi_coset,
        d_m_coset, num_m_coset,
        d_l0, num_l0,
        d_l_last, num_l_last,
        d_l_active_row, num_l_active_row,
        d_y, d_previous_value,
        num_elements, rot_scale, i_size,
        d_result
    );

    // Copy result back to host if needed
    if (!config.is_result_on_device) {
        CHK_IF_RETURN(cudaMemcpyAsync(result, d_result, num_elements * sizeof(E), 
            cudaMemcpyDeviceToHost, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_result, cuda_stream));
    }

    // Clean up device memory
    if (!config.is_table_values_on_device) CHK_IF_RETURN(cudaFreeAsync(d_table_values, cuda_stream));
    if (!config.is_inputs_prods_on_device) CHK_IF_RETURN(cudaFreeAsync(d_inputs_prods, cuda_stream));
    if (!config.is_inputs_inv_sums_on_device) CHK_IF_RETURN(cudaFreeAsync(d_inputs_inv_sums, cuda_stream));
    if (!config.is_coset_on_device) {
        CHK_IF_RETURN(cudaFreeAsync(d_phi_coset, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_m_coset, cuda_stream));
    }
    if (!config.is_l_on_device) {
        CHK_IF_RETURN(cudaFreeAsync(d_l0, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_l_last, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_l_active_row, cuda_stream));
    }
    if (!config.is_y_on_device) CHK_IF_RETURN(cudaFreeAsync(d_y, cuda_stream));
    if (!config.is_previous_value_on_device) CHK_IF_RETURN(cudaFreeAsync(d_previous_value, cuda_stream));

    // Wait for stream to complete if not async
    if (!config.is_async) return CHK_STICKY(cudaStreamSynchronize(cuda_stream));

    return CHK_LAST();
}

/*============================== Gate Evaluation Kernels ==============================*/

template <typename E>
__global__ void gate_evaluation_kernel(
    const E* fixed,
    uint32_t num_fixed_columns,
    uint32_t num_fixed_rows,
    const E* advice,
    uint32_t num_advice_columns,
    uint32_t num_advice_rows,
    const E* instance,
    uint32_t num_instance_columns,
    uint32_t num_instance_rows,
    const E* challenges,
    uint32_t num_challenges,
    const E* beta,
    const E* gamma,
    const E* theta,
    const E* y,
    const uint32_t* calc_types,
    const uint32_t* targets,
    const uint32_t* value_types,
    const uint32_t* value_indices,
    const E* constants,
    uint32_t num_constants,
    const int32_t* rotations,
    uint32_t num_rotations,
    const E* previous_value,
    bool is_prev_zero,
    uint32_t num_calculations,
    uint32_t num_intermediates,
    uint32_t num_elements,
    uint32_t rot_scale,
    uint32_t i_size,
    const uint32_t* horner_value_types,
    const uint32_t* horner_value_indices,
    const uint32_t* horner_offsets,
    const uint32_t* horner_sizes,
    uint32_t num_horner,
    E* result)
{
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // BEST SOLUTION: Use thread-local memory (registers/local memory)
    // Each thread gets its own array automatically - no sharing, no race conditions
    // Stored in fast register file (fastest memory tier on GPU!)
    E intermediates[1024];  // Static size, will be in registers if num_intermediates is reasonable
    
    // Safety check - ensure we don't exceed the static limit
    if (num_intermediates > 1024) return;

    // Initialize THIS thread's intermediates to zero
    for (uint32_t i = 0; i < num_intermediates; i++) {
        intermediates[i] = E::zero();
    }

    // Helper function to compute rotation index on-the-fly
    auto get_rotation_idx = [&](size_t rotation_index) -> size_t {
        int rot = rotations[rotation_index];
        return ((idx + (rot * rot_scale)) % i_size + i_size) % i_size;
    };

    auto get_value = [&](int source_type, size_t column_index, size_t rotation_index) -> E {
        size_t row = get_rotation_idx(rotation_index);
        switch (source_type) {
            case 0: return constants[column_index];
            case 1: return intermediates[column_index];
            case 2: return fixed[column_index * num_fixed_rows + row];
            case 3: return advice[column_index * num_advice_rows + row];
            case 4: return instance[column_index * num_instance_rows + row];
            case 5: return challenges[column_index];
            case 6: return beta[0];
            case 7: return gamma[0];
            case 8: return theta[0];
            case 9: return y[0];
            case 10: return is_prev_zero ? E::zero() : previous_value[idx];
            default: return E::zero();
        }
    };

    auto get_result = [&](int calc_type, size_t calc_idx) -> E {
        E first = get_value(value_types[calc_idx * 2], 
                          value_indices[calc_idx * 4], 
                          value_indices[calc_idx * 4 + 1]);
        E second = get_value(value_types[calc_idx * 2 + 1], 
                           value_indices[calc_idx * 4 + 2], 
                           value_indices[calc_idx * 4 + 3]);

        switch(calc_type) {
            case 0: return first + second; // Add
            case 1: return first - second; // Sub
            case 2: return first * second; // Mul
            case 3: return E::sqr(first);  // Square
            case 4: return first + first;  // Double
            case 5: return E::neg(first);  // Negate
            case 6: {                      // Horner
                uint32_t offset = horner_offsets[calc_idx];
                uint32_t size   = horner_sizes[calc_idx];

                for (uint32_t i = offset; i < offset + size; i++) {
                    E part_value = get_value(
                        horner_value_types[i],
                        horner_value_indices[i * 2],
                        horner_value_indices[i * 2 + 1]
                    );

                    first = first * second + part_value;
                }
          
                return first; 
            }
            case 7: return first;          // Store
            default: return E::zero();
        }
    };

    // Perform calculations
    for (uint32_t calc_idx = 0; calc_idx < num_calculations; calc_idx++) {
        const uint32_t calc_type = calc_types[calc_idx];
        E res = get_result(calc_type, calc_idx);
        int target_idx = targets[calc_idx];
        intermediates[target_idx] = res;
    }

    result[idx] = intermediates[targets[num_calculations - 1]];
}

/*============================== Lookup Constraint Kernels ==============================*/

template <typename E>
__global__ void lookups_constraint_kernel(
    const E* table_values,
    uint32_t num_table_values,
    const E* inputs_prods,
    uint32_t num_inputs_prods,
    const E* inputs_inv_sums,
    uint32_t num_inputs_inv_sums,
    const E* phi_coset,
    uint32_t num_phi_coset,
    const E* m_coset,
    uint32_t num_m_coset,
    const E* l0,
    uint32_t num_l0,
    const E* l_last,
    uint32_t num_l_last,
    const E* l_active_row,
    uint32_t num_l_active_row,
    const E* y,
    const E* previous_value,
    uint32_t num_elements,
    uint32_t rot_scale,
    uint32_t i_size,
    E* result)
{
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int r_next = ((idx + rot_scale) % i_size + i_size) % i_size;

    E lhs = table_values[idx] * inputs_prods[idx] * 
            (phi_coset[r_next] - phi_coset[idx]);
    E rhs = inputs_prods[idx] * 
            (table_values[idx] * inputs_inv_sums[idx] - m_coset[idx]);

    E res = previous_value[idx] * y[0] + 
            l0[idx] * phi_coset[idx];

    res = res * y[0] + l_last[idx] * phi_coset[idx];
    res = res * y[0] + (lhs - rhs) * l_active_row[idx];

    result[idx] = res;
}

/*============================== CUDA Wrapper Functions ==============================*/

template <typename E>
eIcicleError gate_evaluation_cuda(
    const Device& device,
    const GateData<E>& gate_data, 
    const CalculationData<E>& calc_data,
    const HornerData& horner_data,
    const GateOpsConfig& config, 
    E* result)
{
    cudaError_t err = gate_op<E, gate_evaluation_kernel>(
        gate_data.fixed, gate_data.num_fixed_columns, gate_data.num_fixed_rows,
        gate_data.advice, gate_data.num_advice_columns, gate_data.num_advice_rows,
        gate_data.instance, gate_data.num_instance_columns, gate_data.num_instance_rows,
        gate_data.challenges, gate_data.num_challenges,
        gate_data.beta, gate_data.gamma, gate_data.theta, gate_data.y,
        calc_data.calc_types, calc_data.targets, calc_data.value_types, calc_data.value_indices,
        calc_data.constants, calc_data.num_constants,
        calc_data.rotations, calc_data.num_rotations,
        calc_data.previous_value, calc_data.is_prev_zero,
        calc_data.num_calculations, calc_data.num_intermediates,
        calc_data.num_elements, calc_data.rot_scale, calc_data.i_size,
        horner_data.value_types, horner_data.value_indices,
        horner_data.offsets, horner_data.sizes, horner_data.num_horner,
        config, result
    );
    return translateCudaError(err);
}

template <typename E>
eIcicleError lookups_constraint_cuda(
    const Device& device,
    const LookupData<E>& lookup_data, 
    const LookupConfig& config, 
    E* result)
{
    cudaError_t err = lookup_op<E>(
        lookup_data.table_values, lookup_data.num_table_values,
        lookup_data.inputs_prods, lookup_data.num_inputs_prods,
        lookup_data.inputs_inv_sums, lookup_data.num_inputs_inv_sums,
        lookup_data.phi_coset, lookup_data.num_phi_coset,
        lookup_data.m_coset, lookup_data.num_m_coset,
        lookup_data.l0, lookup_data.num_l0,
        lookup_data.l_last, lookup_data.num_l_last,
        lookup_data.l_active_row, lookup_data.num_l_active_row,
        lookup_data.y, lookup_data.previous_value,
        lookup_data.num_elements, lookup_data.rot_scale, lookup_data.i_size,
        result, config
    );
    return translateCudaError(err);
}

/************************************ REGISTRATION ************************************/

REGISTER_GATE_EVALUATION_BACKEND("CUDA", gate_evaluation_cuda<scalar_t>);
REGISTER_LOOKUP_CONSTRAINT_BACKEND("CUDA", lookups_constraint_cuda<scalar_t>);
