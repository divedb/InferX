#include "inferx/engine/engine.h"

#include <mutex>
#include <utility>

#include "engine/session_resources.h"
#include "inferx/engine/engine_core.h"

namespace inferx {

StatusOr<std::unique_ptr<Engine>> Engine::Create(
    const ModelConfig& model, const CacheConfig& cache,
    const SchedulerConfig& scheduler, const ExecutionConfig& execution,
    const ParallelConfig& parallel, std::size_t tokenizer_workers,
    std::size_t tokenizer_queue_limit) {
  INFERX_RETURN_IF_ERROR(model.device.Validate());
  INFERX_RETURN_IF_ERROR(cache.Validate());
  INFERX_RETURN_IF_ERROR(parallel.Validate());
  if (tokenizer_queue_limit == 0) {
    return InvalidArgumentError("Engine: tokenizer queue limit must be positive");
  }
  INFERX_ASSIGN_OR_RETURN(auto pool, TokenizerPool::Create(
      model, tokenizer_workers, tokenizer_queue_limit));
  INFERX_ASSIGN_OR_RETURN(auto core, EngineCore::Create(
      model, cache, scheduler, execution, parallel));
  return std::unique_ptr<Engine>(new Engine(std::move(pool), std::move(core)));
}

StatusOr<std::unique_ptr<Engine>> Engine::CreateForTest(
    std::unique_ptr<TokenizerPool> tokenizers,
    std::unique_ptr<EngineCore> backend) {
  if (!tokenizers) {
    return InvalidArgumentError("Engine: tokenizer pool is required");
  }
  return std::unique_ptr<Engine>(
      new Engine(std::move(tokenizers), std::move(backend)));
}

Engine::Engine(std::unique_ptr<TokenizerPool> tokenizers,
               std::unique_ptr<EngineCore> backend)
    : resources_(std::make_shared<SessionResources>(
          std::move(tokenizers), std::move(backend))) {}

Engine::~Engine() {
  RequestStop();
  WaitStopped();
}

bool Engine::HasInference() const { return resources_->core != nullptr; }

VocabInfo Engine::vocab_info() const { return resources_->vocab; }

EncodeAwaitable Engine::EncodeAsync(EncodeJob job, TaskPoster poster) {
  return resources_->tokenizers->EncodeAsync(std::move(job), std::move(poster));
}

StatusOr<std::string> Engine::Decode(std::span<const TokenId> ids,
                                     bool skip_special_tokens) {
  INFERX_ASSIGN_OR_RETURN(
      auto tokenizer,
      resources_->tokenizers->DecodeTokenizerForCurrentThread());
  return tokenizer->Decode(ids, skip_special_tokens);
}

void Engine::Cancel(RequestId id) {
  if (resources_->core) resources_->core->Cancel(id);
}

void Engine::SetFailureHook(std::function<void(Status)> hook) {
  if (resources_->core) resources_->core->SetFailureHook(std::move(hook));
}

void Engine::RequestStop() {
  resources_->tokenizers->RequestStop();
  if (resources_->core) resources_->core->RequestStop();
}

void Engine::WaitStopped() {
  std::call_once(resources_->joined, [this] {
    resources_->tokenizers->WaitStopped();
    if (resources_->core) resources_->core->WaitStopped();
  });
}

}  // namespace inferx
