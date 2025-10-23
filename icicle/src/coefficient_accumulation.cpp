#include "icicle/backend/coefficient_accumulation_backend.h"
#include "icicle/dispatcher.h"

namespace icicle {

  /*********************************** COEFFICIENT ACCUMULATION ************************/
  ICICLE_DISPATCHER_INST(CoefficientAccumulationDispatcher, coefficient_accumulation, coefficientAccumulationImpl);

  extern "C" eIcicleError CONCAT_EXPAND(ICICLE_FFI_PREFIX, coefficient_accumulation)(
    const CoefficientAccumulationData<field_config::scalar_t>* data,
    const CoefficientAccumulationConfig* config)
  {
      return CoefficientAccumulationDispatcher::execute(
        *data,
        *config
      );
  }

  eIcicleError coefficient_accumulation(
    const CoefficientAccumulationData<field_config::scalar_t>& data,
    const CoefficientAccumulationConfig& config)
  {
    return CONCAT_EXPAND(ICICLE_FFI_PREFIX, coefficient_accumulation)(
      &data,
      &config
    );
  }

} // namespace icicle
