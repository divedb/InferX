#ifndef INFERX_SERVER_COMPLETION_SERVICE_H_
#define INFERX_SERVER_COMPLETION_SERVICE_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "inferx/core/event_stream.h"
#include "inferx/core/status.h"
#include "inferx/core/task_poster.h"
#include "inferx/engine/inference_service.h"
#include "inferx/sampling/sampling_params.h"
#include "server/server_state.h"
#include "server/serving_types.h"
#include "server/tokenizer_pool.h"

namespace inferx::server {

/// \brief Protocol-neutral completion request: what a handler assembles
///        from its RPC and hands to the service (docs/server_design.md
///        §5.5).
struct CompletionRequest {
  /// Raw prompt (text completions) — exactly one of prompt /
  /// messages_json is populated.
  std::string prompt;
  /// Chat messages array, serialized (chat completions); rendered
  /// through the chat template by the encode pool.
  std::string messages_json;
  /// Chat template flags/tools (chat requests only).
  ChatTemplateOptions chat_options;
  /// Assembled sampling parameters (defaults merged, validated).
  sampling::SamplingParams sampling;
};

/// \brief One event on a CompletionStream. The service decides WHEN
///        events flow; the handler decides how to render them (SSE
///        frames or a buffered JSON response).
struct CompletionEvent {
  enum class Kind : std::uint8_t {
    kStarted,    ///< Session accepted; request_id/created valid.
    kTextDelta,  ///< Detokenized incremental text.
    kTerminal,   ///< Terminal: reason/usage/error; exactly once, last.
  };
  Kind kind = Kind::kTerminal;

  /// kTextDelta: the incremental text.
  std::string text_delta;

  /// kStarted (and kTerminal): response metadata.
  RequestId request_id = 0;
  std::int64_t created = 0;

  /// kTerminal fields.
  FinishReason reason = FinishReason::kStopped;
  SessionFailurePhase failure = SessionFailurePhase::kNone;
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
  /// Non-OK only when failure != kNone.
  Status error;
};

using CompletionStream = EventStream<CompletionEvent>;

/// \brief The serving core for completions: admission, prompt
///        preparation, engine submission, and the token→text pump
///        (docs/server_design.md §5.5). Framework-free — the session
///        coroutine runs on the caller's event loop (the TaskPoster).
///
/// The session coroutine IS the request's session: the admission slot
/// (ServerState::Guard) lives in its frame for the whole generation.
/// Incremental detokenization (StreamDetokenizer) and stop-string
/// checking land here when implemented — this is the output-processor
/// layer vLLM puts in its engine.
class CompletionService {
 public:
  struct Deps {
    /// Admission + drain coordination (must be non-null).
    ServerState* state = nullptr;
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
  /// Spawns the session coroutine: admission → encode → context-length
  /// check → id minting → engine submit → the token→text pump.
  /// Failures from any prologue stage arrive as the stream's first
  /// (terminal) event so the handler can still answer with a clean
  /// HTTP status; a kStarted event follows successful submission, then
  /// deltas and the terminal.
  ///
  /// \return The consumer-side stream; never fails synchronously
  ///         (programming errors aside).
  CompletionStream StartSession(CompletionRequest request, TaskPoster poster);

 private:
  Deps deps_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_COMPLETION_SERVICE_H_
