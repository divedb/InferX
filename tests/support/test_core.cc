#include "test_core.h"

#include <thread>
#include <unordered_set>
#include <utility>

#include "inferx/engine/engine_loop.h"
#include "inferx/ops/attention/registry.h"
#include "inferx/ops/attention/runtime.h"
#include "inferx/ops/attention/spec.h"

namespace inferx::test {
namespace {

// The scheduler borrows this executor's attention runtime. EngineLoop
// destroys the scheduler before the executor.
class CpuExecutor final : public StepExecutor {
 public:
  explicit CpuExecutor(Status failure) : failure_(std::move(failure)) {
    attn::AttentionConfig config;
    config.block_size = 4;
    config.max_model_len = 4096;
    config.max_seqs = 32;
    config.max_batch_tokens = 4096;
    config.cache_bytes_budget = 64 * 256;
    config.device = Device::Cpu();
    config.enable_prefix_caching = false;
    config.forced_backend = "reference";
    auto registry = std::make_unique<attn::BackendRegistry>();
    attn::RegisterBuiltinBackends(*registry);
    attn::AttentionSpec layer;
    layer.params = attn::DenseParams{.num_q_heads = 4, .num_kv_heads = 1, .head_dim = 8};
    layer.q_dtype = DataType::kBFloat16;
    layer.kv_dtype = DataType::kBFloat16;
    runtime = attn::AttentionRuntime::Create(
        std::move(registry), config, std::vector{layer}).value();
  }

  StatusOr<ModelRunnerOutput> Execute(const SchedulerOutput& step) override {
    if (!failure_.ok()) return failure_;
    ModelRunnerOutput result;
    for (const auto& request : step.scheduled) {
      const auto id = request.request_id;
      const bool first = started_.insert(id).second;
      SampledTokens sample;
      sample.request_id = id;
      sample.token_ids = {first ? 97 : 98};
      if (!first) sample.finish_reason = FinishReason::kStopped;
      result.samples.push_back(std::move(sample));
    }
    for (auto id : step.finished_request_ids) started_.erase(id);
    return result;
  }

  std::unique_ptr<attn::AttentionRuntime> runtime;

 private:
  Status failure_;
  std::unordered_set<RequestId> started_;
};

}  // namespace

class EngineCorePeer {
 public:
  static std::unique_ptr<EngineCore> Create(Status failure, int capacity,
                                            EngineCommandQueue** queue) {
    auto executor = std::make_unique<CpuExecutor>(std::move(failure));
    auto& runtime = *executor->runtime;
    SchedulerConfig config;
    config.queue_capacity = capacity;
    auto loop = std::make_unique<EngineLoop>(
        config, std::vector<TokenId>{255}, runtime, std::move(executor));
    auto core = std::unique_ptr<EngineCore>(new EngineCore(std::move(loop)));
    if (queue) {
      *queue = &core->loop_->queue();
    } else {
      core->Start();
    }
    return core;
  }

  static void Drive(EngineCore& core, std::function<void()> run) {
    core.thread_ = std::thread(std::move(run));
  }
};

std::unique_ptr<EngineCore> MakeCore(Status failure) {
  return EngineCorePeer::Create(std::move(failure), 64, nullptr);
}

std::unique_ptr<EngineCore> ManualCore(EngineCommandQueue*& queue, int capacity) {
  return EngineCorePeer::Create(OkStatus(), capacity, &queue);
}

std::unique_ptr<EngineCore> ScriptedCore(std::function<void(EngineCommand&)> handle) {
  EngineCommandQueue* queue;
  auto core = ManualCore(queue);
  EngineCorePeer::Drive(*core, [queue, handle = std::move(handle)] {
    bool stop = false;
    while (!stop) {
      queue->WaitUntilReady([] { return false; });
      queue->DrainTo([&](EngineCommand& command) {
        if (std::holds_alternative<StopCommand>(command)) stop = true;
        else handle(command);
      });
    }
  });
  return core;
}

std::unique_ptr<EngineCore> EmbeddingCore(std::vector<float> embedding, Status error) {
  return ScriptedCore([embedding = std::move(embedding), error](EngineCommand& command) {
    auto* submit = std::get_if<SubmitCommand>(&command);
    if (!submit) return;
    StreamEvent batch;
    batch.tokens = {97};
    submit->producer.Push(std::move(batch));
    StreamEvent terminal;
    terminal.terminal = true;
    terminal.reason = error.ok() ? FinishReason::kStopped : FinishReason::kError;
    terminal.num_prompt_tokens = submit->request.NumPromptTokens();
    terminal.embedding = embedding;
    terminal.error = error;
    submit->producer.Push(std::move(terminal));
  });
}

}  // namespace inferx::test
