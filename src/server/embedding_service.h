#ifndef INFERX_SERVER_EMBEDDING_SERVICE_H_
#define INFERX_SERVER_EMBEDDING_SERVICE_H_

#include "inferx/core/task_poster.h"
#include "inferx/engine/inference_service.h"
#include "inferx/engine/session_types.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx::server {

/// \brief The serving core for embeddings: prompt
///        preparation, engine submission, and the terminal event
///        (docs/server_design.md §5.5). Framework-free; the session
///        coroutine runs on the caller's event loop.
class EmbeddingService {
 public:
  struct Deps {
    /// Prompt encode (must be non-null).
    TokenizerPool* tokenizers = nullptr;
    /// Inference service (non-null — routes register only then).
    InferenceService* engine = nullptr;
  };

  explicit EmbeddingService(Deps deps);

  EmbeddingService(const EmbeddingService&) = default;
  EmbeddingService& operator=(const EmbeddingService&) = default;

  /// \brief Starts one embedding session.
  ///
  /// Spawns the session coroutine: encode → submit → the
  /// terminal event (the vector, or the mapped failure).
  ///
  /// \return The consumer-side stream; never fails synchronously
  ///         (programming errors aside).
  EmbeddingStream StartSession(EmbeddingInput request, TaskPoster poster);

 private:
  Deps deps_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_EMBEDDING_SERVICE_H_
