#include "icicle/expression_eval.h"
#include "icicle/backend/expression_eval_backend.h"
#include "icicle/dispatcher.h"

namespace icicle {

  ICICLE_DISPATCHER_INST(ExpressionEvaluationImpl, expression_evaluation, expressionEvaluationImpl);

  template <typename T>
  eIcicleError expression_evaluation(
    const Device& device,
    const ExpressionEvalData<T>& eval_data,
    const ExpressionEvalConfig& config,
    T* results)
  {
    return ICICLE_DISPATCHER_CALL_INST(
      ExpressionEvaluationImpl,
      expression_evaluation,
      device,
      eval_data,
      config,
      results);
  }

  // Explicit template instantiation for common field types
  template eIcicleError expression_evaluation<scalar_t>(
    const Device&,
    const ExpressionEvalData<scalar_t>&,
    const ExpressionEvalConfig&,
    scalar_t*);

} // namespace icicle

