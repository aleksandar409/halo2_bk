#pragma once

#include <functional>
#include "icicle/coefficient_accumulation.h"
#include "icicle/fields/field_config.h"
#include "icicle/curves/params/bn254.h"

namespace icicle {

  using coefficientAccumulationImpl = std::function<eIcicleError(
    const Device& device,
    const CoefficientAccumulationData<bn254::scalar_t>& data,
    const CoefficientAccumulationConfig& config)>;

  void register_coefficient_accumulation(const std::string& deviceType, coefficientAccumulationImpl impl);

#define REGISTER_COEFFICIENT_ACCUMULATION_BACKEND(DEVICE_TYPE, FUNC)                                     \
  namespace {                                                                                          \
    static bool UNIQUE(_reg_coefficient_accumulation) = []() -> bool {                                  \
      register_coefficient_accumulation(DEVICE_TYPE, FUNC);                                             \
      return true;                                                                                     \
    }();                                                                                               \
  }

} // namespace icicle
