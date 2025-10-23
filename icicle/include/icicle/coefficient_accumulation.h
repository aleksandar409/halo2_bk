#pragma once

#include <cstdint>
#include "errors.h"
#include "runtime.h"
#include "icicle/fields/field.h"

namespace icicle {

  struct CoefficientAccumulationConfig {
    icicleStreamHandle stream;
    bool is_data_on_device;
    bool is_async;
  };

  template <typename T>
  struct CoefficientAccumulationData {
    const T* c_values;
    const T* m_values;
    const T* res;
    T* out_buff;
    uint32_t nof_coef;
    uint32_t n_coef;
  };

  static CoefficientAccumulationConfig default_coefficient_accumulation_config()
  {
    return CoefficientAccumulationConfig{
      nullptr,  // stream
      false,    // is_data_on_device
      false     // is_async
    };
  }

  template <typename T>
  eIcicleError coefficient_accumulation(
    const CoefficientAccumulationData<T>& data,
    const CoefficientAccumulationConfig& config
  );

  // Raw FFI function for coefficient accumulation
  extern "C" eIcicleError coefficient_accumulation_raw(
    const void* data,
    const void* config
  );

} // namespace icicle
