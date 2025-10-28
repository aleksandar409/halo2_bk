#include <cuda.h>
#include <cub/cub.cuh>
#include <stdexcept>
#include <thrust/device_vector.h>

#include "icicle/errors.h"
#include "icicle/circuit_elementwise.h"
#include "icicle/backend/circuit_elementwise_backend.h"
#include "gpu-utils/error_handler.h"
#include "error_translation.h"
#include "gpu-utils/utils.h"

#include "icicle/fields/field_config.h"
using namespace field_config;

#define MAX_THREADS_PER_BLOCK 256

// CUDA kernel for element-wise addition
template <typename E>
__global__ void elementwise_add_kernel(const E* a, const E* b, uint64_t size, E* result) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] + b[idx];
    }
}

// CUDA kernel for element-wise subtraction
template <typename E>
__global__ void elementwise_sub_kernel(const E* a, const E* b, uint64_t size, E* result) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] - b[idx];
    }
}

// CUDA kernel for element-wise multiplication
template <typename E>
__global__ void elementwise_mult_kernel(const E* a, const E* b, uint64_t size, E* result) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        result[idx] = a[idx] * b[idx];
    }
}

// CUDA kernel for element-wise multiplicative inverse
template <typename E>
__global__ void elementwise_inverse_kernel(const E* a, uint64_t size, E* result) {
    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Handle zero case - for zero, we can set inverse to zero or use a special value
        // In practice, this should be handled at a higher level to avoid division by zero
        if (a[idx] == E::zero()) {
            result[idx] = E::zero(); // or some special handling
        } else {
            result[idx] = E::inverse(a[idx]);
        }
    }
}

// Generic template function for element-wise operations
template <typename E, void (*Kernel)(const E*, const E*, uint64_t, E*)>
cudaError_t circuit_elementwise_op(
    const E* a, const E* b, uint64_t size, const CircuitElementwiseConfig& config, E* result)
{
    CHK_INIT_IF_RETURN();

    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(config.stream);

    // allocate device memory and copy if input/output not on device already
    a = config.is_a_on_device ? a : allocate_and_copy_to_device(a, size * sizeof(E), cuda_stream);
    b = config.is_b_on_device ? b : allocate_and_copy_to_device(b, size * sizeof(E), cuda_stream);
    E* d_result = config.is_result_on_device ? result : allocate_on_device<E>(size * sizeof(E), cuda_stream);

    // Call the kernel to perform element-wise operation
    uint64_t num_threads = MAX_THREADS_PER_BLOCK;
    uint64_t num_blocks = (size + num_threads - 1) / num_threads;
    Kernel<<<num_blocks, num_threads, 0, cuda_stream>>>(a, b, size, d_result);

    // copy back result to host if need to
    if (!config.is_result_on_device) {
        CHK_IF_RETURN(cudaMemcpyAsync(result, d_result, size * sizeof(E), cudaMemcpyDeviceToHost, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_result, cuda_stream));
    }

    // release device memory, if allocated
    if (!config.is_a_on_device) { CHK_IF_RETURN(cudaFreeAsync((void*)a, cuda_stream)); }
    if (!config.is_b_on_device) { CHK_IF_RETURN(cudaFreeAsync((void*)b, cuda_stream)); }

    // wait for stream to empty if not async
    if (!config.is_async) {
        CHK_IF_RETURN(cudaStreamSynchronize(cuda_stream));
    }

    return cudaSuccess;
}

// Template function for single-input operations (like inverse)
template <typename E, void (*Kernel)(const E*, uint64_t, E*)>
cudaError_t circuit_elementwise_single_op(
    const E* a, uint64_t size, const CircuitElementwiseConfig& config, E* result)
{
    CHK_INIT_IF_RETURN();

    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(config.stream);

    // allocate device memory and copy if input not on device already
    a = config.is_a_on_device ? a : allocate_and_copy_to_device(a, size * sizeof(E), cuda_stream);
    E* d_result = config.is_result_on_device ? result : allocate_on_device<E>(size * sizeof(E), cuda_stream);

    // Call the kernel to perform element-wise operation
    uint64_t num_threads = MAX_THREADS_PER_BLOCK;
    uint64_t num_blocks = (size + num_threads - 1) / num_threads;
    Kernel<<<num_blocks, num_threads, 0, cuda_stream>>>(a, size, d_result);

    // copy back result to host if need to
    if (!config.is_result_on_device) {
        CHK_IF_RETURN(cudaMemcpyAsync(result, d_result, size * sizeof(E), cudaMemcpyDeviceToHost, cuda_stream));
        CHK_IF_RETURN(cudaFreeAsync(d_result, cuda_stream));
    }

    // release device memory, if allocated
    if (!config.is_a_on_device) { CHK_IF_RETURN(cudaFreeAsync((void*)a, cuda_stream)); }

    // wait for stream to empty if not async
    if (!config.is_async) {
        CHK_IF_RETURN(cudaStreamSynchronize(cuda_stream));
    }

    return cudaSuccess;
}

// Explicit template instantiations for BN254 field
template cudaError_t circuit_elementwise_op<field_config::scalar_t, elementwise_add_kernel>(
    const field_config::scalar_t*, const field_config::scalar_t*, uint64_t, 
    const CircuitElementwiseConfig&, field_config::scalar_t*);

template cudaError_t circuit_elementwise_op<field_config::scalar_t, elementwise_sub_kernel>(
    const field_config::scalar_t*, const field_config::scalar_t*, uint64_t, 
    const CircuitElementwiseConfig&, field_config::scalar_t*);

template cudaError_t circuit_elementwise_op<field_config::scalar_t, elementwise_mult_kernel>(
    const field_config::scalar_t*, const field_config::scalar_t*, uint64_t, 
    const CircuitElementwiseConfig&, field_config::scalar_t*);

template cudaError_t circuit_elementwise_single_op<field_config::scalar_t, elementwise_inverse_kernel>(
    const field_config::scalar_t*, uint64_t, 
    const CircuitElementwiseConfig&, field_config::scalar_t*);

// Function implementations for BN254 field
cudaError_t circuit_elementwise_add(
    const field_config::scalar_t* a, const field_config::scalar_t* b, uint64_t size, 
    const CircuitElementwiseConfig& config, field_config::scalar_t* result) {
    return circuit_elementwise_op<field_config::scalar_t, elementwise_add_kernel>(a, b, size, config, result);
}

cudaError_t circuit_elementwise_sub(
    const field_config::scalar_t* a, const field_config::scalar_t* b, uint64_t size, 
    const CircuitElementwiseConfig& config, field_config::scalar_t* result) {
    return circuit_elementwise_op<field_config::scalar_t, elementwise_sub_kernel>(a, b, size, config, result);
}

cudaError_t circuit_elementwise_mult(
    const field_config::scalar_t* a, const field_config::scalar_t* b, uint64_t size, 
    const CircuitElementwiseConfig& config, field_config::scalar_t* result) {
    return circuit_elementwise_op<field_config::scalar_t, elementwise_mult_kernel>(a, b, size, config, result);
}

cudaError_t circuit_elementwise_inverse(
    const field_config::scalar_t* a, uint64_t size, 
    const CircuitElementwiseConfig& config, field_config::scalar_t* result) {
    return circuit_elementwise_single_op<field_config::scalar_t, elementwise_inverse_kernel>(a, size, config, result);
}

// Backend implementation functions that match the dispatcher interface
eIcicleError circuit_elementwise_add_cuda_backend(
    const Device& device,
    const field_config::scalar_t* a,
    const field_config::scalar_t* b,
    uint64_t size,
    const CircuitElementwiseConfig& config,
    field_config::scalar_t* result) {
    cudaError_t cuda_error = circuit_elementwise_add(a, b, size, config, result);
    return (cuda_error == cudaSuccess) ? eIcicleError::SUCCESS : eIcicleError::UNKNOWN_ERROR;
}

eIcicleError circuit_elementwise_sub_cuda_backend(
    const Device& device,
    const field_config::scalar_t* a,
    const field_config::scalar_t* b,
    uint64_t size,
    const CircuitElementwiseConfig& config,
    field_config::scalar_t* result) {
    cudaError_t cuda_error = circuit_elementwise_sub(a, b, size, config, result);
    return (cuda_error == cudaSuccess) ? eIcicleError::SUCCESS : eIcicleError::UNKNOWN_ERROR;
}

eIcicleError circuit_elementwise_mult_cuda_backend(
    const Device& device,
    const field_config::scalar_t* a,
    const field_config::scalar_t* b,
    uint64_t size,
    const CircuitElementwiseConfig& config,
    field_config::scalar_t* result) {
    cudaError_t cuda_error = circuit_elementwise_mult(a, b, size, config, result);
    return (cuda_error == cudaSuccess) ? eIcicleError::SUCCESS : eIcicleError::UNKNOWN_ERROR;
}

eIcicleError circuit_elementwise_inverse_cuda_backend(
    const Device& device,
    const field_config::scalar_t* a,
    uint64_t size,
    const CircuitElementwiseConfig& config,
    field_config::scalar_t* result) {
    cudaError_t cuda_error = circuit_elementwise_inverse(a, size, config, result);
    return (cuda_error == cudaSuccess) ? eIcicleError::SUCCESS : eIcicleError::UNKNOWN_ERROR;
}

// Register the CUDA backend implementations
REGISTER_CIRCUIT_ELEMENTWISE_ADD_BACKEND("CUDA", circuit_elementwise_add_cuda_backend);
REGISTER_CIRCUIT_ELEMENTWISE_SUB_BACKEND("CUDA", circuit_elementwise_sub_cuda_backend);
REGISTER_CIRCUIT_ELEMENTWISE_MULT_BACKEND("CUDA", circuit_elementwise_mult_cuda_backend);
REGISTER_CIRCUIT_ELEMENTWISE_INVERSE_BACKEND("CUDA", circuit_elementwise_inverse_cuda_backend);

