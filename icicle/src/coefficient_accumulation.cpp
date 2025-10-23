#include "icicle/backend/coefficient_accumulation_backend.h"
#include "icicle/dispatcher.h"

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
    // Cast the void pointers to the correct types
    const CoefficientAccumulationData<bn254::scalar_t>* typed_data = 
      static_cast<const CoefficientAccumulationData<bn254::scalar_t>*>(data);
    const CoefficientAccumulationConfig* typed_config = 
      static_cast<const CoefficientAccumulationConfig*>(config);
    
    return CONCAT_EXPAND(ICICLE_FFI_PREFIX, coefficient_accumulation)(
      typed_data,
      typed_config
    );
  }

} // namespace icicle
