#include "icicle/permutation_ops.h"
#include "icicle/backend/permutation_ops_backend.h"
#include "icicle/device.h"
#include "icicle/runtime.h"
#include "icicle/utils/log.h"
#include "icicle/utils/utils.h"
#include <unordered_map>

namespace icicle {

  std::unordered_map<std::string, permutationEvaluationImpl>& get_permutation_evaluation_backend_map()
  {
    static std::unordered_map<std::string, permutationEvaluationImpl> s_permutation_eval_backend;
    return s_permutation_eval_backend;
  }

  void register_permutation_evaluation(const std::string& deviceType, permutationEvaluationImpl impl)
  {
    get_permutation_evaluation_backend_map()[deviceType] = impl;
  }

  template <typename T>
  eIcicleError permutation_evaluation(
    const PermutationData<T>& perm_data,
    const PermutationConfig& config,
    T* results)
  {
    Device device = get_active_device();
    auto& backend_map = get_permutation_evaluation_backend_map();
    auto it = backend_map.find(device.get_device_type());
    if (it == backend_map.end()) {
      ICICLE_LOG_ERROR << "Permutation evaluation backend not found for device " << device;
      return eIcicleError::API_NOT_IMPLEMENTED;
    }
    return it->second(device, perm_data, config, results);
  }

  // Explicit template instantiation
  template eIcicleError permutation_evaluation<scalar_t>(
    const PermutationData<scalar_t>&,
    const PermutationConfig&,
    scalar_t*);

  // C-style wrapper for FFI
  extern "C" eIcicleError CONCAT_EXPAND(ICICLE_FFI_PREFIX, permutation_evaluation)(
    const PermutationData<scalar_t>* perm_data,
    const PermutationConfig* config,
    scalar_t* results)
  {
    return permutation_evaluation(*perm_data, *config, results);
  }

} // namespace icicle

