#include "inferx/engine/engine.h"

#include <mutex>
#include <utility>

#include "engine/session_resources.h"
#include "inferx/engine/engine_core.h"

namespace inferx {

StatusOr<std::unique_ptr<Engine>> Engine::Create(
    const ModelConfig& model, const CacheConfig& cache,
    const SchedulerConfig& scheduler, const ExecutionConfig& execution,
    const ParallelConfig& parallel, std::shared_ptr<TokenizerService> tokenizers) {
  if (!tokenizers) return InvalidArgumentError("Engine requires a tokenizer service");
  INFERX_RETURN_IF_ERROR(model.device.Validate());
  INFERX_RETURN_IF_ERROR(cache.Validate());
  INFERX_RETURN_IF_ERROR(parallel.Validate());
  INFERX_ASSIGN_OR_RETURN(auto core, EngineCore::Create(
      model, cache, scheduler, execution, parallel));
  return std::unique_ptr<Engine>(new Engine(std::move(tokenizers), std::move(core)));
}

StatusOr<std::unique_ptr<Engine>> Engine::CreateForTest(
    std::shared_ptr<TokenizerService> tokenizers,
    std::unique_ptr<EngineCore> backend) {
  if (!tokenizers) {
    return InvalidArgumentError("Engine requires a tokenizer service");
  }
  if (!backend) return InvalidArgumentError("Engine requires a backend");
  return std::unique_ptr<Engine>(
      new Engine(std::move(tokenizers), std::move(backend)));
}

Engine::Engine(std::shared_ptr<TokenizerService> tokenizers,
               std::unique_ptr<EngineCore> backend)
    : resources_(std::make_shared<SessionResources>(
          std::move(tokenizers), std::move(backend))) {}

Engine::~Engine() {
  RequestStop();
  WaitStopped();
}

void Engine::Cancel(RequestId id) {
  resources_->core->Cancel(id);
}

void Engine::SetFailureHook(std::function<void(Status)> hook) {
  resources_->core->SetFailureHook(std::move(hook));
}

void Engine::RequestStop() {
  resources_->stopping.store(true);
  resources_->core->RequestStop();
}

void Engine::WaitStopped() {
  std::call_once(resources_->joined, [this] {
    resources_->core->WaitStopped();
  });
}

}  // namespace inferx
