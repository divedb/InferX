#ifndef INFERX_ENGINE_ENGINE_H_
#define INFERX_ENGINE_ENGINE_H_

#include <functional>
#include <memory>

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/engine/engine_core.h"
#include "inferx/engine/session_types.h"
#include "inferx/tokenizer/tokenizer_service.h"

namespace inferx {

struct SessionResources;

/// Shares a TokenizerService and owns EngineCore and one ID sequence shared by all
/// generation and embedding sessions.
class Engine {
 public:
  static StatusOr<std::unique_ptr<Engine>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler, const ExecutionConfig& execution,
      const ParallelConfig& parallel, std::shared_ptr<TokenizerService> tokenizers);

  static StatusOr<std::unique_ptr<Engine>> CreateForTest(
      std::shared_ptr<TokenizerService> tokenizers,
      std::unique_ptr<EngineCore> backend);

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  /// Start a text or chat session. Failures before submission produce a
  /// single terminal event. Keep the poster running until the session ends.
  [[nodiscard]] CompletionStream Generate(GenerationInput input, TaskPoster poster);

  /// Returns one terminal event. A backend without vector output reports
  /// Unimplemented after submission. Keep the poster running until delivery.
  [[nodiscard]] EmbeddingStream Embed(EmbeddingInput input, TaskPoster poster);

  /// Idempotent. Unknown and already finished IDs are ignored.
  void Cancel(RequestId id);
  void SetFailureHook(std::function<void(Status)> hook);
  /// Stop inference. The shared tokenizer service has its own lifecycle.
  void RequestStop();
  /// Join the engine after RequestStop. Posted continuations run on the caller.
  void WaitStopped();

 private:
  Engine(std::shared_ptr<TokenizerService> tokenizers,
         std::unique_ptr<EngineCore> backend);
  std::shared_ptr<SessionResources> resources_;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_ENGINE_H_
