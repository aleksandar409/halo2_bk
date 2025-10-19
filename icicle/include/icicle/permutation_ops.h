#ifndef ICICLE_PERMUTATION_OPS_H
#define ICICLE_PERMUTATION_OPS_H

#include "icicle/runtime.h"
#include "icicle/errors.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    icicleStreamHandle stream;
    bool is_async;
    bool is_data_on_device;
} PermutationConfig;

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
    const PermutationConfig* config
);

#ifdef __cplusplus
}
#endif

#endif // ICICLE_PERMUTATION_OPS_H

