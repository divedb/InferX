#include "inferx/ops/cuda/status.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"

#include "inferx/ops/cuda/moe.h"

namespace inferx::ops::cuda {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float LogitDot(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                          int hidden, int lane) {
  // One warp owns one expert: lanes stride the hidden dimension and the
  // warp shuffles reduce, so experts never share a reduction.
  float partial = 0.0f;
  for (int d = lane; d < hidden; d += 32) {
    partial += __bfloat162float(x[d]) * __bfloat162float(w[d]);
  }
  for (int offset = 16; offset > 0; offset /= 2) {
    partial += __shfl_down_sync(0xffffffffu, partial, offset);
  }
  return partial;
}

/// \brief One block per token row.
///
/// Thread e < num_experts computes that expert's logit (plus optional bias),
/// then the block runs the scoring policy: top-k over the (possibly biased
/// or sigmoid-transformed) scores, weights from the chosen variant, and the
/// optional renormalization and routed scale. Deterministic: selection is a
/// scan with a fixed tie-break toward the lower index.
__global__ void RouteTokensKernel(const __nv_bfloat16* __restrict__ hidden,
                                  const __nv_bfloat16* __restrict__ weight,
                                  const __nv_bfloat16* __restrict__ bias,
                                  const float* __restrict__ correction, int rows, int hidden_dim,
                                  int experts, RoutingConfig config, int* __restrict__ indices,
                                  float* __restrict__ weights) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float logits[1024];
  const int warp = tid / 32, lane = tid % 32, warps = blockDim.x / 32;
  for (int e = warp; e < experts; e += warps) {
    float logit = LogitDot(hidden + int64_t(row) * hidden_dim,
                           weight + int64_t(e) * hidden_dim, hidden_dim, lane);
    if (bias != nullptr) logit += __bfloat162float(bias[e]);
    if (lane == 0) logits[e] = logit;
  }
  __syncthreads();
  if (tid != 0) return;

  float scores[512];
  bool selectable[512];
  for (int e = 0; e < experts; ++e) {
    scores[e] = config.scoring == RouterScoring::kSigmoidGroupTopk
                    ? 1.0f / (1.0f + expf(-logits[e]))
                    : logits[e];
    selectable[e] = true;
  }
  if (config.scoring == RouterScoring::kSigmoidGroupTopk && config.group_count > 1) {
    // Grouped selection: rank groups by the sum of their top-2 biased
    // scores, keep the top group_topk groups, and mask everyone else out
    // of the final top-k. Group scores live past the expert logits.
    const int per_group = experts / config.group_count;
    float* group_scores = logits + experts;
    for (int g = 0; g < config.group_count; ++g) {
      float best = -INFINITY, second = -INFINITY;
      for (int i = 0; i < per_group; ++i) {
        float s = scores[g * per_group + i];
        if (correction != nullptr) s += correction[g * per_group + i];
        if (s > best) {
          second = best;
          best = s;
        } else if (s > second) {
          second = s;
        }
      }
      group_scores[g] = best + second;
    }
    for (int kept = 0; kept < config.group_topk; ++kept) {
      int best_g = -1;
      float best = -INFINITY;
      for (int g = 0; g < config.group_count; ++g) {
        if (group_scores[g] > best) {
          best = group_scores[g];
          best_g = g;
        }
      }
      if (best_g < 0) break;
      group_scores[best_g] = -INFINITY;
      for (int i = 0; i < per_group; ++i) selectable[best_g * per_group + i] = true;
    }
  }

  float selected[64];
  int chosen[64];
  for (int k = 0; k < config.topk; ++k) {
    int best_e = -1;
    float best = -INFINITY;
    for (int e = 0; e < experts; ++e) {
      float s = scores[e];
      if (correction != nullptr && config.scoring == RouterScoring::kSigmoidGroupTopk) {
        s += correction[e];
      }
      if (selectable[e] && s > best) {
        best = s;
        best_e = e;
      }
    }
    if (best_e < 0) break;
    selectable[best_e] = false;
    chosen[k] = best_e;
    selected[k] =
        config.scoring == RouterScoring::kSigmoidGroupTopk ? scores[best_e] : logits[best_e];
  }

  if (config.scoring == RouterScoring::kSoftmaxTopkRenorm) {
    // Softmax over the selected logits == renormalized full softmax.
    float max_logit = -INFINITY;
    for (int k = 0; k < config.topk; ++k) max_logit = fmaxf(max_logit, selected[k]);
    float sum = 0.0f;
    for (int k = 0; k < config.topk; ++k) {
      selected[k] = expf(selected[k] - max_logit);
      sum += selected[k];
    }
    for (int k = 0; k < config.topk; ++k) selected[k] /= sum;
  } else if (config.normalize) {
    float sum = 0.0f;
    for (int k = 0; k < config.topk; ++k) sum += selected[k];
    for (int k = 0; k < config.topk; ++k) selected[k] /= (sum + 1e-20f);
  }
  for (int k = 0; k < config.topk; ++k) {
    selected[k] *= config.routing_scale;
    indices[int64_t(row) * config.topk + k] = chosen[k];
    weights[int64_t(row) * config.topk + k] = selected[k];
  }
}

__global__ void HistogramKernel(const int* __restrict__ indices, int64_t total,
                                int* __restrict__ counts) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  atomicAdd(&counts[indices[i]], 1);
}

__global__ void ScatterSlotsKernel(const int* __restrict__ indices,
                                   const float* __restrict__ weights, const int* offsets,
                                   int* cursor, int topk, int64_t total, int* token_rows,
                                   float* weights_by_slot) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int expert = indices[i];
  const int64_t slot = offsets[expert] + atomicAdd(&cursor[expert], 1);
  token_rows[slot] = static_cast<int>(i / topk);
  weights_by_slot[slot] = weights[i];
}

__global__ void GatherKernel(const __nv_bfloat16* __restrict__ hidden,
                             const int* __restrict__ token_rows, int hidden_dim,
                             int64_t slots, __nv_bfloat16* __restrict__ out) {
  const int64_t slot = blockIdx.x;
  if (slot >= slots) return;
  const __nv_bfloat16* row = hidden + int64_t(token_rows[slot]) * hidden_dim;
  __nv_bfloat16* dst = out + slot * hidden_dim;
  for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) dst[d] = row[d];
}

__global__ void ScatterAddKernel(const __nv_bfloat16* __restrict__ expert_rows,
                                 const int* __restrict__ token_rows,
                                 const float* __restrict__ weights_by_slot, int hidden_dim,
                                 int64_t count, __nv_bfloat16* __restrict__ out) {
  const int64_t slot = blockIdx.x;
  if (slot >= count) return;
  const float w = weights_by_slot[slot];
  const __nv_bfloat16* src = expert_rows + slot * hidden_dim;
  __nv_bfloat16* dst = out + int64_t(token_rows[slot]) * hidden_dim;
  for (int d = threadIdx.x; d < hidden_dim; d += blockDim.x) {
    dst[d] = __float2bfloat16(__bfloat162float(dst[d]) + w * __bfloat162float(src[d]));
  }
}

/// One thread per expert: the prefix scan over E <= 512 counters is a
/// serial loop, microseconds at this size, and keeps the dispatch
/// entirely on the device (the host scan forced a stream sync).
__global__ void ExclusiveScanKernel(const int* __restrict__ counts,
                                    int* __restrict__ offsets, int num_experts) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int running = 0;
    offsets[0] = 0;
    for (int e = 0; e < num_experts; ++e) {
      running += counts[e];
      offsets[e + 1] = running;
    }
  }
}

/// Fills the CUTLASS grouped-GEMM problem descriptors from the device-side
/// dispatch: per expert e, problem {m = counts[e], n, k}, A = x +
/// offsets[e] * x_stride, B = weights + e * n * w_stride, C = y +
/// offsets[e] * y_stride. No host round-trip anywhere.
__global__ void BuildSegmentDescriptorsKernel(
    const int* __restrict__ counts, const int* __restrict__ offsets,
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y, int num_experts, int n_cols, int64_t x_stride,
    int64_t w_stride, int64_t y_stride, int* __restrict__ problems,
    int64_t* __restrict__ descriptors) {
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_experts) return;
  problems[3 * e + 0] = counts[e];  // GemmCoord{m, n, k}
  problems[3 * e + 1] = n_cols;
  problems[3 * e + 2] = static_cast<int>(x_stride);
  descriptors[e] = reinterpret_cast<int64_t>(x + int64_t(offsets[e]) * x_stride);
  descriptors[num_experts + e] = reinterpret_cast<int64_t>(w + int64_t(e) * n_cols * w_stride);
  descriptors[2 * num_experts + e] = reinterpret_cast<int64_t>(y + int64_t(offsets[e]) * y_stride);
  descriptors[3 * num_experts + e] = x_stride;
  descriptors[4 * num_experts + e] = w_stride;
  descriptors[5 * num_experts + e] = y_stride;
}

}  // namespace

Status RouteTokens(OpContext& ctx, const Tensor& hidden, const Tensor& router_weight,
                   const Tensor* router_bias, const Tensor* correction_bias,
                   const RoutingConfig& config, Tensor& topk_indices, Tensor& topk_weights) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  const int experts = router_weight.Dim(0);
  if (experts > 512) return UnimplementedError("router kernel supports up to 512 experts");
  if (config.topk > 64) return UnimplementedError("router kernel supports up to 64 selected");
  RouteTokensKernel<<<static_cast<uint32_t>(hidden.Dim(0)), kThreads, 0,
                      ctx.GetStream().As<cudaStream_t>()>>>(
      static_cast<const __nv_bfloat16*>(hidden.Data()),
      static_cast<const __nv_bfloat16*>(router_weight.Data()),
      router_bias == nullptr ? nullptr
                             : static_cast<const __nv_bfloat16*>(router_bias->Data()),
      correction_bias == nullptr ? nullptr : static_cast<const float*>(correction_bias->Data()),
      static_cast<int>(hidden.Dim(0)), static_cast<int>(hidden.Dim(1)), experts, config,
      static_cast<int*>(topk_indices.Data()), static_cast<float*>(topk_weights.Data()));
  return CudaStatus(cudaGetLastError(), "route tokens");
}

Status ExpertHistogram(OpContext& ctx, const Tensor& topk_indices, int64_t num_experts,
                       Tensor& counts) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  cudaStream_t stream = ctx.GetStream().As<cudaStream_t>();
  INFERX_RETURN_IF_ERROR(CudaStatus(
      cudaMemsetAsync(counts.Data(), 0, num_experts * sizeof(int), stream), "zero counts"));
  const int64_t total = topk_indices.Numel();
  HistogramKernel<<<static_cast<uint32_t>((total + kThreads - 1) / kThreads), kThreads, 0,
                    stream>>>(static_cast<const int*>(topk_indices.Data()), total,
                              static_cast<int*>(counts.Data()));
  return CudaStatus(cudaGetLastError(), "expert histogram");
}

Status ScatterSlots(OpContext& ctx, const Tensor& topk_indices, const Tensor& topk_weights,
                    const Tensor& offsets, Tensor& cursor, Tensor& token_rows,
                    Tensor& weights_by_slot) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  cudaStream_t stream = ctx.GetStream().As<cudaStream_t>();
  const int64_t experts = offsets.Numel() - 1;
  INFERX_RETURN_IF_ERROR(CudaStatus(
      cudaMemsetAsync(cursor.Data(), 0, experts * sizeof(int), stream), "zero cursor"));
  const int64_t total = topk_indices.Numel();
  ScatterSlotsKernel<<<static_cast<uint32_t>((total + kThreads - 1) / kThreads), kThreads, 0,
                       stream>>>(
      static_cast<const int*>(topk_indices.Data()),
      static_cast<const float*>(topk_weights.Data()), static_cast<const int*>(offsets.Data()),
      static_cast<int*>(cursor.Data()), static_cast<int>(topk_indices.Dim(1)), total,
      static_cast<int*>(token_rows.Data()), static_cast<float*>(weights_by_slot.Data()));
  return CudaStatus(cudaGetLastError(), "scatter slots");
}

Status GatherRoutedTokens(OpContext& ctx, const Tensor& hidden, const Tensor& token_rows,
                          Tensor& out) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  GatherKernel<<<static_cast<uint32_t>(token_rows.Numel()), kThreads, 0,
                 ctx.GetStream().As<cudaStream_t>()>>>(
      static_cast<const __nv_bfloat16*>(hidden.Data()),
      static_cast<const int*>(token_rows.Data()), static_cast<int>(hidden.Dim(1)),
      token_rows.Numel(), static_cast<__nv_bfloat16*>(out.Data()));
  return CudaStatus(cudaGetLastError(), "gather routed tokens");
}

Status ScatterRoutedOutputs(OpContext& ctx, const Tensor& expert_rows,
                            const Tensor& token_rows, const Tensor& weights_by_slot,
                            int64_t begin, int64_t count, Tensor& out) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  ScatterAddKernel<<<static_cast<uint32_t>(count), kThreads, 0,
                     ctx.GetStream().As<cudaStream_t>()>>>(
      static_cast<const __nv_bfloat16*>(expert_rows.Data()) + begin * expert_rows.Dim(1),
      static_cast<const int*>(token_rows.Data()) + begin,
      static_cast<const float*>(weights_by_slot.Data()) + begin,
      static_cast<int>(expert_rows.Dim(1)), count, static_cast<__nv_bfloat16*>(out.Data()));
  return CudaStatus(cudaGetLastError(), "scatter routed outputs");
}

Status ExclusiveScanCounts(OpContext& ctx, const Tensor& counts, Tensor& offsets) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  ExclusiveScanKernel<<<1, 1, 0, ctx.GetStream().As<cudaStream_t>()>>>(
      static_cast<const int*>(counts.Data()), static_cast<int*>(offsets.Data()),
      static_cast<int>(counts.Numel()));
  return CudaStatus(cudaGetLastError(), "exclusive scan");
}

namespace {

/// The segment-GEMM kernel: CUTLASS's Ampere grouped GEMM. A row-major
/// [m, k] activation times a column-major [k, n] weight (the checkpoint's
/// row-major [n, k] expert weight is exactly that, read the other way)
/// into a row-major [m, n] output. Two stages keep the shared-memory
/// footprint under the non-opt-in 48 KiB budget (sm_89: 100 KiB/SM,
/// below the four-stage threshold); the pointer/size arrays are all
/// device-resident, which is the point (flashinfer's SegmentGEMM wrapper
/// over the same configuration needs a cutlass/util header the vendored
/// subset does not ship, hence this direct launch).
using SegmentGemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    cutlass::bfloat16_t,                    // Element A
    cutlass::layout::RowMajor,              // Layout A
    cutlass::ComplexTransform::kNone, 8,    // Granularity A
    cutlass::bfloat16_t,                    // Element B
    cutlass::layout::ColumnMajor,           // Layout B (weight)
    cutlass::ComplexTransform::kNone, 8,    // Granularity B
    cutlass::bfloat16_t,                    // Element C/D
    cutlass::layout::RowMajor,              // Layout C/D
    float,                                  // Accumulator
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,  // Threadblock shape
    cutlass::gemm::GemmShape<64, 64, 32>,    // Warp shape
    cutlass::gemm::GemmShape<16, 8, 16>,     // Instruction shape
    cutlass::epilogue::thread::LinearCombination<cutlass::bfloat16_t, 8, float, float>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    2>::GemmKernel;

int ThreadblockCount(OpContext& ctx) {
  int sm_count = 0;
  if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount,
                             static_cast<int>(ctx.GetDevice().Index())) != cudaSuccess ||
      sm_count <= 0) {
    return 16;  // Conservative fallback if the query fails.
  }
  return 2 * sm_count;
}

}  // namespace

Status SegmentGemm(OpContext& ctx, const Tensor& counts, const Tensor& offsets,
                   const Tensor& x, const Tensor& weights, Tensor& y, int64_t n,
                   Tensor& problems, Tensor& descriptors) {
  INFERX_RETURN_IF_ERROR(ctx.Runtime().Activate());
  cudaStream_t stream = ctx.GetStream().As<cudaStream_t>();
  const int experts = static_cast<int>(counts.Numel());
  const int64_t x_stride = x.Dim(1);
  const int64_t w_stride = weights.Dim(1);
  const int64_t y_stride = y.Dim(1);

  BuildSegmentDescriptorsKernel<<<static_cast<uint32_t>((experts + kThreads - 1) / kThreads),
                                  kThreads, 0, stream>>>(
      static_cast<const int*>(counts.Data()), static_cast<const int*>(offsets.Data()),
      static_cast<const __nv_bfloat16*>(x.Data()),
      static_cast<const __nv_bfloat16*>(weights.Data()),
      static_cast<__nv_bfloat16*>(y.Data()), experts, static_cast<int>(n), x_stride, w_stride,
      y_stride, static_cast<int*>(problems.Data()),
      static_cast<int64_t*>(descriptors.Data()));
  INFERX_RETURN_IF_ERROR(CudaStatus(cudaGetLastError(), "build segment descriptors"));

  // Descriptor views into the [6E] flat buffer: pointer arrays then
  // stride arrays, each of length E.
  auto* desc = static_cast<int64_t*>(descriptors.Data());

  using GemmGrouped = cutlass::gemm::device::GemmGrouped<SegmentGemmKernel>;
  using EpilogueOutputOp = typename SegmentGemmKernel::Epilogue::OutputOp;
  typename EpilogueOutputOp::Params epilogue(1.0f, 0.0f);
  typename GemmGrouped::Arguments args(
      reinterpret_cast<cutlass::gemm::GemmCoord*>(problems.Data()), experts,
      ThreadblockCount(ctx), epilogue,
      reinterpret_cast<cutlass::bfloat16_t**>(desc),
      reinterpret_cast<cutlass::bfloat16_t**>(desc + experts),
      reinterpret_cast<cutlass::bfloat16_t**>(desc + 2 * experts),
      reinterpret_cast<cutlass::bfloat16_t**>(desc + 2 * experts),
      reinterpret_cast<int64_t*>(desc + 3 * experts),
      reinterpret_cast<int64_t*>(desc + 4 * experts),
      reinterpret_cast<int64_t*>(desc + 5 * experts),
      reinterpret_cast<int64_t*>(desc + 5 * experts));

  GemmGrouped gemm;
  cutlass::Status status = gemm.initialize(args, /*workspace=*/nullptr, stream);
  if (status != cutlass::Status::kSuccess) {
    return InternalError("segment gemm initialize failed: ",
                         cutlassGetStatusString(status));
  }
  status = gemm.run(stream);
  if (status != cutlass::Status::kSuccess) {
    return InternalError("segment gemm run failed: ", cutlassGetStatusString(status));
  }
  return CudaStatus(cudaGetLastError(), "segment gemm");
}

}  // namespace inferx::ops::cuda
