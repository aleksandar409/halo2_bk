#ifndef ICICLE_PERMUTATION_OPS_BACKEND_H
#define ICICLE_PERMUTATION_OPS_BACKEND_H

#include "icicle/permutation_ops.h"

namespace icicle {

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
    const PermutationConfig* config);

} // namespace icicle

#endif // ICICLE_PERMUTATION_OPS_BACKEND_H

