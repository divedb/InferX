#include "inferx/engine/engine_core.h"

#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "inferx/core/logging.h"
#include "inferx/engine/engine_loop.h"
#include "inferx/engine/model_runner.h"
#include "inferx/engine/request.h"

namespace inferx {

StatusOr<std::unique_ptr<EngineCore>> EngineCore::Create(
    const ModelConfig& model, const CacheConfig& cache,
    const SchedulerConfig& scheduler, const ExecutionConfig& execution,
    const ParallelConfig& parallel) {
  INFERX_ASSIGN_OR_RETURN(
      auto runner, ModelRunner::Create(model, cache, scheduler, execution, parallel));

  const auto& eos_token_ids = runner->GetModelSpec().eos_token_ids;
  if (eos_token_ids.empty()) {
    return InvalidArgumentError("model declares no eos token id");
  }

  auto loop = std::make_unique<EngineLoop>(
      scheduler, eos_token_ids, *runner->Attention(),
      std::make_unique<ModelRunnerStepExecutor>(runner.get()));
  auto core = std::unique_ptr<EngineCore>(new EngineCore(std::move(loop)));
  core->runner_ = std::move(runner);
  core->Start();
  return core;
}

EngineCore::EngineCore(std::unique_ptr<EngineLoop> loop)
    : loop_(std::move(loop)) {}

void EngineCore::Start() {
  thread_ = std::thread([this] { loop_->Run(); });
}

EngineCore::~EngineCore() {
  RequestStop();
  WaitStopped();
}

StatusOr<RequestStream> EngineCore::Submit(Request request, TaskPoster poster) {
  return loop_->Submit(std::move(request), std::move(poster));
}

void EngineCore::Cancel(RequestId id) {
  const Status pushed = loop_->queue().Push(CancelCommand{id});
  if (!pushed.ok()) {
    INFERX_LOG(INFO) << "EngineCore::Cancel(" << id << ") dropped: " << pushed;
  }
}

void EngineCore::SetFailureHook(std::function<void(Status)> hook) {
  loop_->SetFailureHook(std::move(hook));
}

void EngineCore::RequestStop() { loop_->queue().RequestStop(); }

void EngineCore::WaitStopped() {
  std::call_once(joined_, [this] {
    if (thread_.joinable()) thread_.join();
  });
}

}  // namespace inferx
