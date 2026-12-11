#ifndef INFERX_ENGINE_REQUEST_STREAM_H_
#define INFERX_ENGINE_REQUEST_STREAM_H_

#include <vector>

#include "inferx/core/event_stream.h"
#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "inferx/tokenizer/id.h"

namespace inferx {

/// \brief One delivery on the engine's request stream: an incremental
///        output-token batch, or the terminal event (exactly once,
///        always last).
struct StreamEvent {
  /// Terminal marker. Terminal events carry reason/embedding/error and
  /// no tokens.
  bool terminal = false;

  /// Incremental output batch (non-terminal events only).
  std::vector<TokenId> tokens;

  // ---- Terminal fields --------------------------------------------------

  FinishReason reason = FinishReason::kStopped;
  /// Embedding vector (embedding requests only; empty for completions).
  std::vector<float> embedding;
  /// Prompt size in tokens (reported once, on the terminal event).
  int num_prompt_tokens = 0;
  /// Non-OK only when reason == kError.
  Status error;
};

/// The engine's token-delivery stream: an EventStream over StreamEvent
/// (docs/server_design.md §4). The serving core consumes it and
/// republishes detokenized text as a CompletionStream.
using RequestStream = EventStream<StreamEvent>;
using RequestStreamProducer = EventStreamProducer<StreamEvent>;

}  // namespace inferx

#endif  // INFERX_ENGINE_REQUEST_STREAM_H_
