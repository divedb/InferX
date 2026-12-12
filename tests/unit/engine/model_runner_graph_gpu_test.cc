// Decode-graph parity gate (docs/design_review.md §5.7): the synthetic
// Qwen3 checkpoint runs the same prefill + decode sequence through a
// real ModelRunner twice — once eager, once replaying the captured
// uniform-decode ladder — and every step's logits must agree. With
// three requests the decode batch pads up to the bs=4 graph, so the
// kNullBlockId sink-page padding path is exercised too.

#include "inferx/engine/model_runner.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "gtest/gtest.h"

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/device_runtime.h"
#include "inferx/dist/comm.h"
#include "inferx/engine/scheduler_output.h"
#include "inferx/models/load_options.h"
#include "inferx/models/registry.h"
#include "inferx/ops/attention/runtime.h"

#include "synthetic_qwen3.h"

namespace inferx {
namespace {

std::vector<TokenId> MakePrompt(int64_t id, int64_t len) {
  std::mt19937 rng(static_cast<unsigned>(id * 7919));
  std::vector<TokenId> ids(len);
  for (auto& v : ids) v = static_cast<TokenId>(rng() % models::kSyntheticVocab);
  return ids;
}

/// Runs one prefill step plus `kDecodeSteps` uniform decode steps over
/// three greedy requests and returns every step's logits (bf16 rows
/// widened to f32), in execution order.
std::vector<std::vector<float>> RunDecodeSequence(const std::string& dir,
                                                  bool enable_graphs) {
  DeviceRuntime* rt = *RuntimeFor(Device::Cuda(0));
  EXPECT_TRUE(rt->Activate().ok());
  OwnedStream stream = *rt->Streams().CreateStream(StreamPriority::kNormal);

  models::ModelLoadOptions options;
  options.directory = dir;
  options.device = rt->device();
  auto model = *models::BuildModel(options);

  SingleRankComm comm;
  ModelRunner runner(std::move(model), rt, stream.Get(), &comm,
                     /*is_driver_rank=*/true);
  EXPECT_TRUE(runner.LoadModel(options).ok());

  SchedulerConfig scheduler;
  scheduler.max_num_seqs = 8;
  scheduler.max_num_batched_tokens = 256;
  EXPECT_TRUE(runner.ProfileRun(scheduler).ok());

  CacheConfig cache;
  cache.block_size = static_cast<std::int64_t>(models::kSyntheticBlockSize);
  cache.enable_prefix_caching = false;
  EXPECT_TRUE(runner.InitializeKVCache(1LL << 28, cache, scheduler).ok());

  runner.EnableLogitsCapture();
  ExecutionConfig execution;
  execution.enable_cuda_graphs = enable_graphs;
  EXPECT_TRUE(runner.CaptureGraphs(execution).ok());

  attn::AttentionRuntime* attention = runner.Attention();
  constexpr int64_t kPromptLen = 5;
  constexpr int64_t kDecodeSteps = 6;
  const std::vector<RequestId> ids{1, 2, 3};
  std::vector<std::vector<TokenId>> prompts;
  for (const RequestId id : ids) prompts.push_back(MakePrompt(id, kPromptLen));

  // The scheduler publishes each request's whole block table per group,
  // concatenated in batch order — mirror that off the facade.
  auto flatten_tables = [&](SchedulerOutput& step) {
    std::vector<int32_t>& table = step.group_block_ids[0];
    table.clear();
    for (const RequestId id : ids) {
      const absl::Span<const int32_t> blocks =
          attention->Cache().GroupBlocks(id, 0);
      table.insert(table.end(), blocks.begin(), blocks.end());
    }
  };

  // Prefill: all three requests in one (eager) step; greedy sampling so
  // both runs draw identical tokens.
  {
    SchedulerOutput step;
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_TRUE(
          attention->Cache().Reserve(ids[i], GrowthTarget{0, kPromptLen}).ok());
      step.scheduled.push_back(
          ScheduledRequest{.request_id = ids[i],
                           .num_new_tokens = static_cast<int>(kPromptLen)});
      NewRequestData fresh;
      fresh.request_id = ids[i];
      fresh.prompt_token_ids = absl::MakeConstSpan(prompts[i]);
      fresh.sampling_params.temperature = 0.0f;
      step.scheduled_new_reqs.push_back(fresh);
    }
    step.total_num_scheduled_tokens =
        static_cast<int>(kPromptLen * ids.size());
    flatten_tables(step);
    auto out = runner.ExecuteModel(step);
    EXPECT_TRUE(out.ok()) << out.status();
  }

  for (int64_t d = 0; d < kDecodeSteps; ++d) {
    const int64_t computed = kPromptLen + d;
    SchedulerOutput step;
    for (const RequestId id : ids) {
      EXPECT_TRUE(attention->Cache()
                      .Reserve(id, GrowthTarget{computed, computed + 1})
                      .ok());
      step.scheduled.push_back(ScheduledRequest{.request_id = id,
                                                .num_new_tokens = 1});
      step.scheduled_cached_reqs.push_back(CachedRequestUpdate{
          .request_id = id,
          .num_computed_tokens = static_cast<int>(computed + 1)});
    }
    step.total_num_scheduled_tokens = static_cast<int>(ids.size());
    flatten_tables(step);
    auto out = runner.ExecuteModel(step);
    EXPECT_TRUE(out.ok()) << out.status();
  }

  // Read back every captured logits tensor: [num_reqs, vocab] bf16.
  std::vector<std::vector<float>> all;
  for (const Tensor& logits : runner.CapturedLogits()) {
    const int64_t rows = logits.Dim(0), cols = logits.Dim(1);
    std::vector<uint16_t> bits(static_cast<size_t>(rows * cols));
    EXPECT_TRUE(rt->Memory()
                    .Copy(bits.data(), logits.Data(), bits.size() * 2,
                          CopyKind::kDeviceToHost)
                    .ok());
    std::vector<float> f32(bits.size());
    for (size_t i = 0; i < bits.size(); ++i) {
      f32[i] = std::bit_cast<float>(static_cast<uint32_t>(bits[i]) << 16);
    }
    all.push_back(std::move(f32));
  }
  return all;
}

TEST(ModelRunnerGraphGpuTest, DecodeReplayMatchesEager) {
  auto device_result = RuntimeFor(Device::Cuda(0));
  if (!device_result.ok()) {
    GTEST_SKIP() << "no CUDA runtime available: " << device_result.status();
  }

  const std::string dir = ::testing::TempDir() + "/inferx_graph_parity";
  models::WriteSyntheticCheckpoint(dir, models::MakeSyntheticWeights(20261009));

  const std::vector<std::vector<float>> eager =
      RunDecodeSequence(dir, /*enable_graphs=*/false);
  const std::vector<std::vector<float>> graphed =
      RunDecodeSequence(dir, /*enable_graphs=*/true);

  // One prefill + six decode steps' logits, [3, vocab] each.
  ASSERT_EQ(eager.size(), graphed.size());
  ASSERT_EQ(eager.size(), 7);
  for (size_t s = 0; s < eager.size(); ++s) {
    ASSERT_EQ(eager[s].size(), graphed[s].size());
    ASSERT_EQ(eager[s].size(), 3 * models::kSyntheticVocab);
    // The graph pads the 3-request decode batch to its captured bs=4:
    // real rows must still land on the same argmax, with drift bounded
    // by the batch-shape GEMM retiling of bf16 arithmetic.
    for (size_t row = 0; row < 3; ++row) {
      const size_t base = row * models::kSyntheticVocab;
      float max_abs = 0.f;
      size_t arg_eager = 0, arg_graph = 0;
      for (size_t i = 0; i < models::kSyntheticVocab; ++i) {
        const float e = eager[s][base + i], g = graphed[s][base + i];
        max_abs = std::max(max_abs, std::abs(e - g));
        if (e > eager[s][base + arg_eager]) arg_eager = i;
        if (g > graphed[s][base + arg_graph]) arg_graph = i;
      }
      EXPECT_EQ(arg_eager, arg_graph)
          << "step " << s << " row " << row << " drift = " << max_abs;
      EXPECT_LT(max_abs, 0.25f)
          << "step " << s << " row " << row << " drift = " << max_abs;
    }
  }
}

}  // namespace
}  // namespace inferx
