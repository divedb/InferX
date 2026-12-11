#ifndef INFERX_OPS_CUDA_MOE_H_
#define INFERX_OPS_CUDA_MOE_H_

#include <cstdint>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/core/tensor.h"
#include "inferx/ops/op_context.h"
#include "inferx/ops/moe.h"

namespace inferx::ops::cuda {

Status RouteTokens(OpContext& ctx, const Tensor& hidden, const Tensor& router_weight,
                   const Tensor* router_bias, const Tensor* correction_bias,
                   const RoutingConfig& config, Tensor& topk_indices, Tensor& topk_weights);
Status ExpertHistogram(OpContext& ctx, const Tensor& topk_indices, int64_t num_experts,
                       Tensor& counts);
Status ScatterSlots(OpContext& ctx, const Tensor& topk_indices, const Tensor& topk_weights,
                    const Tensor& offsets, Tensor& cursor, Tensor& token_rows,
                    Tensor& weights_by_slot);
Status GatherRoutedTokens(OpContext& ctx, const Tensor& hidden, const Tensor& token_rows,
                          Tensor& out);
Status ScatterRoutedOutputs(OpContext& ctx, const Tensor& expert_rows,
                            const Tensor& token_rows, const Tensor& weights_by_slot,
                            int64_t begin, int64_t count, Tensor& out);

/// \brief Exclusive scan over the expert histogram, on the device:
///        counts [E] -> offsets [E+1]. Replaces the host-side scan (and
///        its device sync) of BuildExpertDispatch.
Status ExclusiveScanCounts(OpContext& ctx, const Tensor& counts, Tensor& offsets);

/// \brief Segment (grouped) GEMM with device-resident descriptors.
///
/// For expert e: rows [offsets[e], offsets[e+1]) of `x` (row stride
/// x.Dim(1), the reduction extent k) times weight rows [e*n, (e+1)*n) of
/// `weights` (row stride weights.Dim(1)) land in rows of `y` at the same
/// offsets (row stride y.Dim(1) == n). The [n, k] expert weight stored
/// row-major is column-major from the GEMM's [k, n] perspective — the
/// layout the CUTLASS grouped kernel takes through the column-major
/// weight path.
///
/// \param counts, offsets  Device int32 tensors from the dispatch.
/// \param problems         Caller scratch [3E] int32: per-expert
///                         (m, n, k) problem sizes, filled on device.
/// \param descriptors      Caller scratch [6E] int64, filled on device:
///                         [0,E) A pointers, [E,2E) B pointers,
///                         [2E,3E) C pointers, [3E,4E) A strides,
///                         [4E,5E) B strides, [5E,6E) C strides.
Status SegmentGemm(OpContext& ctx, const Tensor& counts, const Tensor& offsets,
                   const Tensor& x, const Tensor& weights, Tensor& y, int64_t n,
                   Tensor& problems, Tensor& descriptors);

}  // namespace inferx::ops::cuda

#endif  // INFERX_OPS_CUDA_MOE_H_
