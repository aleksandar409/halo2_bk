#pragma once

#include "icicle/circuit_elementwise.h"

namespace icicle {

/**
 * @brief Backend-specific implementation for circuit element-wise operations.
 */
struct CircuitElementwiseBackend {
    template <typename T>
    static cudaError_t add(
        const T* a, const T* b, uint64_t size, 
        const CircuitElementwiseConfig& config, T* result) {
        return circuit_elementwise_add(a, b, size, config, result);
    }

    template <typename T>
    static cudaError_t sub(
        const T* a, const T* b, uint64_t size, 
        const CircuitElementwiseConfig& config, T* result) {
        return circuit_elementwise_sub(a, b, size, config, result);
    }

    template <typename T>
    static cudaError_t mult(
        const T* a, const T* b, uint64_t size, 
        const CircuitElementwiseConfig& config, T* result) {
        return circuit_elementwise_mult(a, b, size, config, result);
    }

    template <typename T>
    static cudaError_t inverse(
        const T* a, uint64_t size, 
        const CircuitElementwiseConfig& config, T* result) {
        return circuit_elementwise_inverse(a, size, config, result);
    }
};

} // namespace icicle
