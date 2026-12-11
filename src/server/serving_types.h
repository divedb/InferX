#ifndef INFERX_SERVER_SERVING_TYPES_H_
#define INFERX_SERVER_SERVING_TYPES_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "inferx/tokenizer/id.h"

namespace inferx::server {

// ---------------------------------------------------------------------------
// Vocabulary metadata (read once at startup from the tokenizer pool).

struct VocabInfo {
  TokenId max_token_id = 0;
  std::optional<TokenId> eos_token_id;
  int64_t model_max_len = 0;
};

// ---------------------------------------------------------------------------
// Result types shared between the HTTP layer and formatting.

struct CompletionResult {
  FinishReason reason = FinishReason::kStopped;
  std::string text;
  Status error;                                // non-OK only when kError.
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
};

struct TokenizeResult {
  std::vector<TokenId> tokens;
  std::uint32_t count = 0;
};

struct DetokenizeResult {
  std::string text;
};

struct EmbeddingResult {
  std::vector<float> embedding;
  std::uint32_t prompt_tokens = 0;
};

// ---------------------------------------------------------------------------
// TaskPoster — event-loop abstraction. The HTTP layer constructs it from
// the handler's trantor loop; framework-free code uses it to post work
// and arm timers (and to resume suspended coroutines) without importing
// any framework header.

struct TaskPoster {
  std::function<void(std::function<void()>)> post;
  std::function<void(std::function<void()>, double delay_seconds)> post_after;
};

// ---------------------------------------------------------------------------
// Request metadata for response formatting.

struct RequestMeta {
  std::string id;
  std::string model;
  std::int64_t created = 0;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_SERVING_TYPES_H_
