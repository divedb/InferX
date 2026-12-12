#ifndef INFERX_SERVER_COMPLETION_SERVICE_H_
#define INFERX_SERVER_COMPLETION_SERVICE_H_

#include "inferx/core/task_poster.h"
#include "inferx/engine/inference_service.h"
#include "inferx/engine/session_types.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx::server {

/// \brief The serving core for completions: prompt
///        preparation, engine submission, and the token→text pump
///        (docs/server_design.md §5.5). Framework-free — the session
///        coroutine runs on the caller's event loop (the TaskPoster).
class CompletionService {
 public:
  struct Deps {
    /// Prompt encode + per-thread decode (must be non-null).
    TokenizerPool* tokenizers = nullptr;
    /// Inference service (non-null — routes register only then).
    InferenceService* engine = nullptr;
    /// Vocabulary metadata (context-length check).
    VocabInfo vocab;
  };

  explicit CompletionService(Deps deps);

  CompletionService(const CompletionService&) = default;
  CompletionService& operator=(const CompletionService&) = default;

  /// \brief Starts one generation session.
  ///
  /// Spawns the session coroutine: encode → context-length
  /// check → id minting → engine submit → the token→text pump.
  /// Failures from any prologue stage arrive as the stream's first
  /// (terminal) event so the handler can still answer with a clean
  /// HTTP status; a kStarted event follows successful submission, then
  /// deltas and the terminal.
  ///
  /// \return The consumer-side stream; never fails synchronously
  ///         (programming errors aside).
  CompletionStream StartSession(GenerationInput request, TaskPoster poster);

 private:
  Deps deps_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_COMPLETION_SERVICE_H_
