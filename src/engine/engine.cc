#include "inferx/engine/engine.h"

#include <mutex>
#include <utility>

#include "engine/session_resources.h"
#include "inferx/engine/engine_core.h"

namespace inferx {

class Engine::Impl {
 public:
  Impl(std::unique_ptr<TokenizerPool> pool,
       std::unique_ptr<InferenceService> backend)
      : core(dynamic_cast<EngineCore*>(backend.get())),
        resources{std::move(pool), std::move(backend), {}} {
    resources.vocab = resources.tokenizers->vocab_info();
  }

  // Only EngineCore owns a loop. Injected inference fakes have no lifecycle.
  EngineCore* const core;
  SessionResources resources;
  std::once_flag joined;
};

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
    std::unique_ptr<InferenceService> backend) {
  if (!tokenizers) {
    return InvalidArgumentError("Engine: tokenizer pool is required");
  }
  return std::unique_ptr<Engine>(
      new Engine(std::move(tokenizers), std::move(backend)));
}

Engine::Engine(std::unique_ptr<TokenizerPool> tokenizers,
               std::unique_ptr<InferenceService> backend)
    : impl_(std::make_unique<Impl>(std::move(tokenizers), std::move(backend))) {}

Engine::~Engine() {
  RequestStop();
  WaitStopped();
}

SessionResources SessionResources::From(const Engine& engine) {
  return engine.impl_->resources;
}

bool Engine::HasInference() const { return impl_->resources.engine != nullptr; }

VocabInfo Engine::vocab_info() const { return impl_->resources.vocab; }

EncodeAwaitable Engine::EncodeAsync(EncodeJob job, TaskPoster poster) {
  return impl_->resources.tokenizers->EncodeAsync(std::move(job),
                                                  std::move(poster));
}

StatusOr<std::string> Engine::Decode(std::span<const TokenId> ids,
                                     bool skip_special_tokens) {
  INFERX_ASSIGN_OR_RETURN(
      auto tokenizer,
      impl_->resources.tokenizers->DecodeTokenizerForCurrentThread());
  return tokenizer->Decode(ids, skip_special_tokens);
}

void Engine::SetFailureHook(std::function<void(Status)> hook) {
  if (impl_->core) impl_->core->SetFailureHook(std::move(hook));
}

void Engine::RequestStop() {
  impl_->resources.tokenizers->RequestStop();
  if (impl_->core) impl_->core->RequestStop();
}

void Engine::WaitStopped() {
  std::call_once(impl_->joined, [this] {
    impl_->resources.tokenizers->WaitStopped();
    if (impl_->core) impl_->core->WaitStopped();
  });
}

}  // namespace inferx
