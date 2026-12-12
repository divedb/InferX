#ifndef INFERX_ENGINE_SESSION_TYPES_H_
#define INFERX_ENGINE_SESSION_TYPES_H_

#include <cstdint>
#include <string>
#include <vector>

#include "inferx/core/event_stream.h"
#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "inferx/sampling/sampling_params.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx {

/// Stage at which a session failed. Protocol adapters choose the error mapping.
enum class SessionFailurePhase : std::uint8_t {
  kNone = 0,        ///< Success (no failure).
  kEncode,          ///< Prompt preparation failed (queue full, etc.).
  kContextLength,   ///< Prompt + max_tokens exceeds the model context.
  kEngine,          ///< Submit refused or the engine failed the request.
};

struct GenerationInput {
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

/// A generation emits a start, zero or more text deltas, and one terminal.
/// A failure before submission emits only the terminal.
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

struct EmbeddingInput {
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

}  // namespace inferx

#endif  // INFERX_ENGINE_SESSION_TYPES_H_
