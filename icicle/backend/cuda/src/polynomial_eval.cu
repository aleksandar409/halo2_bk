#include "icicle/backend/polynomial_eval_backend.h"
#include "icicle/fields/field_config.h"
#include "icicle/device.h"
#include <cuda_runtime.h>

namespace poly_eval {

using namespace field_config;

template <typename S>
__global__ void eval_polynomials_kernel(
    const S* coeffs,
    const uint32_t* offsets,
    const uint32_t* lengths,
    const S* eval_points,
    S* results,
    uint32_t num_polys)
{
  uint32_t poly_idx = blockIdx.x;
  if (poly_idx >= num_polys) {
    return;
  }

  const uint32_t start = offsets[poly_idx];
  const uint32_t len = lengths[poly_idx];
  const S point = eval_points[poly_idx];

  S acc = len ? coeffs[start + len - 1] : S::zero();
  for (int32_t i = static_cast<int32_t>(len) - 2; i >= 0; --i) {
    acc = acc * point + coeffs[start + i];
  }
  if (len == 0) {
    acc = S::zero();
  }
  results[poly_idx] = acc;
}

template <typename S>
cudaError_t eval_polynomials_cuda(
    const PolyEvalBatch<S>& batch,
    S* results,
    cudaStream_t stream)
{
  if (batch.num_polys == 0) {
    return cudaSuccess;
  }

  const dim3 block_dim(1);
  const dim3 grid_dim(batch.num_polys);

  eval_polynomials_kernel<S><<<grid_dim, block_dim, 0, stream>>>(
      batch.coeffs,
      batch.offsets,
      batch.lengths,
      batch.eval_points,
      results,
      batch.num_polys);

  return cudaGetLastError();
}

template cudaError_t eval_polynomials_cuda<scalar_t>(
    const PolyEvalBatch<scalar_t>&,
    scalar_t*,
    cudaStream_t);

} // namespace poly_eval

namespace icicle {

using namespace field_config;

static eIcicleError polynomial_eval_cuda_backend(
    const Device& device,
    const PolyEvalBatch<scalar_t>& batch,
    scalar_t* results)
{
  cudaStream_t stream = batch.config.stream
      ? static_cast<cudaStream_t>(batch.config.stream)
      : nullptr;

  cudaError_t err = poly_eval::eval_polynomials_cuda(batch, results, stream);
  if (err != cudaSuccess) {
    return eIcicleError::UNKNOWN_ERROR;
  }

  if (!batch.config.is_async) {
    if (stream) {
      err = cudaStreamSynchronize(stream);
    } else {
      err = cudaDeviceSynchronize();
    }
    if (err != cudaSuccess) {
      return eIcicleError::UNKNOWN_ERROR;
    }
  }

  return eIcicleError::SUCCESS;
}

REGISTER_POLYNOMIAL_EVAL_BACKEND("CUDA", polynomial_eval_cuda_backend);

} // namespace icicle
