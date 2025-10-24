#include "icicle/backend/coefficient_accumulation_backend.h"
#include "icicle/dispatcher.h"
#include <iostream>

namespace icicle {

  /*********************************** COEFFICIENT ACCUMULATION ************************/
  ICICLE_DISPATCHER_INST(CoefficientAccumulationDispatcher, coefficient_accumulation, coefficientAccumulationImpl);

  extern "C" eIcicleError CONCAT_EXPAND(ICICLE_FFI_PREFIX, coefficient_accumulation)(
    const CoefficientAccumulationData<bn254::scalar_t>* data,
    const CoefficientAccumulationConfig* config)
  {
      return CoefficientAccumulationDispatcher::execute(
        *data,
        *config
      );
  }

  eIcicleError coefficient_accumulation(
    const CoefficientAccumulationData<bn254::scalar_t>& data,
    const CoefficientAccumulationConfig& config)
  {
    return CONCAT_EXPAND(ICICLE_FFI_PREFIX, coefficient_accumulation)(
      &data,
      &config
    );
  }

  // Raw FFI function for coefficient accumulation
  extern "C" eIcicleError coefficient_accumulation_raw(
    const void* data,
    const void* config)
  {
    std::cout << "[C++ DEBUG] coefficient_accumulation_raw called" << std::endl;
    
    // Cast the void pointers to the correct types
    const CoefficientAccumulationData<bn254::scalar_t>* typed_data = 
      static_cast<const CoefficientAccumulationData<bn254::scalar_t>*>(data);
    const CoefficientAccumulationConfig* typed_config = 
      static_cast<const CoefficientAccumulationConfig*>(config);
    
    std::cout << "[C++ DEBUG] Data parameters: nof_coef=" << typed_data->nof_coef 
              << ", n_coef=" << typed_data->n_coef << std::endl;
    std::cout << "[C++ DEBUG] Pointers: c_values=" << typed_data->c_values 
              << ", m_values=" << typed_data->m_values << std::endl;
    std::cout << "[C++ DEBUG] Pointers: res=" << typed_data->res 
              << ", out_buff=" << typed_data->out_buff << std::endl;
    
    eIcicleError result = CONCAT_EXPAND(ICICLE_FFI_PREFIX, coefficient_accumulation)(
      typed_data,
      typed_config
    );
    
    std::cout << "[C++ DEBUG] coefficient_accumulation_raw result: " << static_cast<int>(result) << std::endl;
    
    return result;
  }

} // namespace icicle
