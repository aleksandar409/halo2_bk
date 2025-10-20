#pragma once

#include <functional>
#include "icicle/expression_eval.h"

namespace icicle {

  /**
   * Backend implementation function type for expression evaluation
   */
  template <typename T>
  using expressionEvaluationImpl = std::function<eIcicleError(
      const Device& device,
      const ExpressionEvalData<T>& eval_data,
      const ExpressionEvalConfig& config,
      T* results)>;

  /**
   * Register a backend implementation for expression evaluation
   */
  template <typename T>
  void register_expression_evaluation_backend(const std::string& device_type, expressionEvaluationImpl<T> impl);

  #define REGISTER_EXPRESSION_EVALUATION_BACKEND(DEVICE_TYPE, FUNC) \
    namespace { \
      static bool UNIQUE_NAME(reg_expression_eval) = []() -> bool { \
        register_expression_evaluation_backend<scalar_t>(DEVICE_TYPE, FUNC); \
        return true; \
      }(); \
    }

} // namespace icicle

