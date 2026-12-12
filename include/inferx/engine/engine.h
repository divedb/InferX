#ifndef INFERX_ENGINE_ENGINE_H_
#define INFERX_ENGINE_ENGINE_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/engine/engine_core.h"
#include "inferx/engine/session_types.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx {

struct SessionResources;

/// Owns the tokenizer pool, EngineCore and one ID sequence shared by all
/// generation and embedding sessions.
class Engine {
 public:
  static StatusOr<std::unique_ptr<Engine>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler, const ExecutionConfig& execution,
      const ParallelConfig& parallel, std::size_t tokenizer_workers,
      std::size_t tokenizer_queue_limit);

  /// A null backend provides only tokenization, without loading a model.
  static StatusOr<std::unique_ptr<Engine>> CreateForTest(
      std::unique_ptr<TokenizerPool> tokenizers,
      std::unique_ptr<EngineCore> backend);

  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  [[nodiscard]] bool HasInference() const;
  [[nodiscard]] VocabInfo vocab_info() const;
  /// Await immediately. Keep the caller's event loop alive through resumption.
  EncodeAwaitable EncodeAsync(EncodeJob job, TaskPoster poster);
  StatusOr<std::string> Decode(std::span<const TokenId> ids,
                               bool skip_special_tokens = true);

  /// Start a text or chat session. Failures before submission produce a
  /// single terminal event. Keep the poster running until the session ends.
  [[nodiscard]] CompletionStream Generate(GenerationInput input, TaskPoster poster);

  /// Returns one terminal event. A backend without vector output reports
  /// Unimplemented after submission. Keep the poster running until delivery.
  [[nodiscard]] EmbeddingStream Embed(EmbeddingInput input, TaskPoster poster);

  /// Idempotent. Unknown and already finished IDs are ignored.
  void Cancel(RequestId id);
  void SetFailureHook(std::function<void(Status)> hook);
  /// Reject new work and let accepted encode jobs finish.
  void RequestStop();
  /// Join workers after RequestStop. Posted continuations run on the caller.
  void WaitStopped();

 private:
  Engine(std::unique_ptr<TokenizerPool> tokenizers,
         std::unique_ptr<EngineCore> backend);
  std::shared_ptr<SessionResources> resources_;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_ENGINE_H_
