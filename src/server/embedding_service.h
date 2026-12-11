#ifndef INFERX_SERVER_EMBEDDING_SERVICE_H_
#define INFERX_SERVER_EMBEDDING_SERVICE_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "inferx/core/event_stream.h"
#include "inferx/core/status.h"
#include "inferx/core/task_poster.h"
#include "inferx/engine/inference_service.h"
#include "server/server_state.h"
#include "server/serving_types.h"
#include "server/tokenizer_pool.h"

namespace inferx::server {

/// \brief Protocol-neutral embedding request (docs/server_design.md
///        §5.5).
struct EmbeddingRequest {
  /// Raw prompt to embed.
  std::string prompt;
};

/// \brief The embedding session's single event: the terminal, carrying
///        the vector on success or the failure otherwise.
struct EmbeddingEvent {
  bool terminal = true;  ///< Embeddings have no deltas.
  SessionFailurePhase failure = SessionFailurePhase::kNone;
  Status error;
  std::vector<float> embedding;
  std::uint32_t prompt_tokens = 0;
  /// Response metadata.
  RequestId request_id = 0;
  std::int64_t created = 0;
};

using EmbeddingStream = EventStream<EmbeddingEvent>;

/// \brief The serving core for embeddings: admission, prompt
///        preparation, engine submission, and the terminal event
///        (docs/server_design.md §5.5). Framework-free; the session
///        coroutine runs on the caller's event loop.
class EmbeddingService {
 public:
  struct Deps {
    /// Admission + drain coordination (must be non-null).
    ServerState* state = nullptr;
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
  /// Spawns the session coroutine: admission → encode → submit → the
  /// terminal event (the vector, or the mapped failure).
  ///
  /// \return The consumer-side stream; never fails synchronously
  ///         (programming errors aside).
  EmbeddingStream StartSession(EmbeddingRequest request, TaskPoster poster);

 private:
  Deps deps_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_EMBEDDING_SERVICE_H_
