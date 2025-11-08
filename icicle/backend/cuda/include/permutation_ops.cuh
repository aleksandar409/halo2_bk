#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace permutation {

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
);

template <typename S>
cudaError_t permutation_denominator_accumulate_cuda(
    S* d_modified,
    const S* d_column,
    const S* d_permuted,
    S beta,
    S gamma,
    uint32_t len,
    cudaStream_t stream
);

template <typename S>
cudaError_t permutation_numerator_accumulate_cuda(
    S* d_modified,
    const S* d_column,
    S beta,
    S gamma,
    S delta_base,
    S omega,
    uint32_t len,
    cudaStream_t stream
);

template <typename S>
cudaError_t permutation_prefix_product_cuda(
    const S* fractions,
    S* output,
    S last_z,
    uint32_t len,
    cudaStream_t stream
);

} // namespace permutation

