#ifndef INFERX_SERVER_SERVING_TYPES_H_
#define INFERX_SERVER_SERVING_TYPES_H_

#include <cstdint>
#include <string>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "inferx/tokenizer/id.h"

namespace inferx::server {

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
// Request metadata for response formatting.

struct RequestMeta {
  std::string id;
  std::string model;
  std::int64_t created = 0;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_SERVING_TYPES_H_
