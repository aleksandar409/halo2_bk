#include "icicle/permutation_ops.h"
#include "icicle/backend/permutation_ops_backend.h"
#include "icicle/dispatcher.h"

namespace icicle {

  ICICLE_DISPATCHER_INST(PermutationEvaluationDispatcher, permutation_evaluation, permutationEvaluationImpl);

  extern "C" eIcicleError CONCAT_EXPAND(ICICLE_FFI_PREFIX, permutation_evaluation)(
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
      return PermutationEvaluationDispatcher::execute(
        permutation_products,
        fixed_cosets,
        advice_cosets,
        instance_cosets,
        perm_cosets,
        l0,
        l_last,
        l_active_row,
        column_types,
        column_indices,
        beta,
        gamma,
        y,
        delta_start,
        extended_omega,
        values,
        extended_len,
        num_sets,
        chunk_len,
        num_fixed,
        num_advice,
        num_instance,
        rot_scale,
        isize,
        blinding_factors,
        config
      );
  }

  eIcicleError permutation_evaluation(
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
    return CONCAT_EXPAND(ICICLE_FFI_PREFIX, permutation_evaluation)(
      permutation_products,
      fixed_cosets,
      advice_cosets,
      instance_cosets,
      perm_cosets,
      l0,
      l_last,
      l_active_row,
      column_types,
      column_indices,
      beta,
      gamma,
      y,
      delta_start,
      extended_omega,
      values,
      extended_len,
      num_sets,
      chunk_len,
      num_fixed,
      num_advice,
      num_instance,
      rot_scale,
      isize,
      blinding_factors,
      config
    );
  }

}

