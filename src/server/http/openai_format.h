#ifndef INFERX_SERVER_HTTP_OPENAI_FORMAT_H_
#define INFERX_SERVER_HTTP_OPENAI_FORMAT_H_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/sampling/sampling_params.h"
#include "inferx/tokenizer/id.h"
#include "inferx/tokenizer/prompt.h"
#include "server/serving_types.h"

namespace inferx::server::openai {

// ---------------------------------------------------------------------------
// Parsed RPC types (OpenAI-specific, used only in the HTTP layer).

struct ChatMessage {
  std::string role;
  std::string content;
};

struct StreamOptions {
  bool include_usage = false;
};

struct ChatCompletionRpc {
  std::string model;
  std::vector<ChatMessage> messages;
  std::string messages_json;
  std::string tools_json;
  std::string tool_choice_json;

  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<std::int64_t> top_k;
  std::optional<float> min_p;
  std::optional<float> repetition_penalty;
  std::optional<float> presence_penalty;
  std::optional<float> frequency_penalty;
  std::optional<std::uint32_t> max_tokens;
  std::optional<std::uint32_t> min_tokens;
  std::optional<std::uint64_t> seed;
  std::optional<bool> ignore_eos;
  std::vector<std::string> stop_strings;
  std::vector<std::int32_t> stop_token_ids;
  std::optional<std::map<std::int32_t, float>> logit_bias;

  bool stream = false;
  StreamOptions stream_options;
  std::string user;
};

struct TextCompletionRpc {
  std::string model;
  std::string prompt;
  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<std::int64_t> top_k;
  std::optional<float> min_p;
  std::optional<float> repetition_penalty;
  std::optional<float> presence_penalty;
  std::optional<float> frequency_penalty;
  std::optional<std::uint32_t> max_tokens;
  std::optional<std::uint32_t> min_tokens;
  std::optional<std::uint64_t> seed;
  std::optional<bool> ignore_eos;
  std::vector<std::string> stop_strings;
  std::vector<std::int32_t> stop_token_ids;
  std::optional<std::map<std::int32_t, float>> logit_bias;
  bool stream = false;
  StreamOptions stream_options;
  std::string user;
};

struct TokenizeRpc {
  Prompt prompt;
  /// Applies to text inputs; chat prompts are always rendered and
  /// encoded without added special tokens.
  EncodeOptions encode_options{};
  std::string model;
};

struct DetokenizeRpc {
  std::vector<TokenId> tokens;
  std::string model;
};

struct EmbeddingRpc {
  std::string input;
  std::string model;
};

// ---------------------------------------------------------------------------
// Response types (for formatting).

struct Usage {
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
  std::uint32_t total_tokens = 0;
};

struct ChatChunk {
  std::string id;
  std::string model;
  std::int64_t created = 0;
  std::uint32_t index = 0;
  std::string delta_content;
  std::string finish_reason;
  std::optional<Usage> usage;
};

struct CompletionChunk {
  std::string id;
  std::string model;
  std::int64_t created = 0;
  std::uint32_t index = 0;
  std::string delta_text;
  std::string finish_reason;
  std::optional<Usage> usage;
};

// ---------------------------------------------------------------------------
// Parsing.

StatusOr<ChatCompletionRpc> ParseChatCompletion(std::string_view body);
StatusOr<TextCompletionRpc> ParseTextCompletion(std::string_view body);
StatusOr<TokenizeRpc> ParseTokenizeRequest(std::string_view body);
StatusOr<DetokenizeRpc> ParseDetokenizeRequest(std::string_view body);
StatusOr<EmbeddingRpc> ParseEmbeddingRequest(std::string_view body);

// ---------------------------------------------------------------------------
// Formatting — full responses.

std::string FormatChatResponse(const CompletionResult& result,
                               const RequestMeta& meta);
std::string FormatCompletionResponse(const CompletionResult& result,
                                     const RequestMeta& meta);
std::string FormatTokenizeResponse(const TokenizeResult& result);
std::string FormatDetokenizeResponse(const DetokenizeResult& result);
std::string FormatEmbeddingResponse(const EmbeddingResult& result,
                                    const RequestMeta& meta);

// ---------------------------------------------------------------------------
// Formatting — SSE chunk payloads (JSON only, no "data:" framing).

std::string ToJson(const ChatChunk& chunk);
std::string ToJson(const CompletionChunk& chunk);

// ---------------------------------------------------------------------------
// Other formatting.

std::string ModelsJson(const std::string& served_model_name,
                       std::int64_t created);
std::string ErrorBody(std::string_view message, std::string_view type,
                      std::string_view code, std::string_view param = "");
std::string FinishReasonString(FinishReason reason);

// ---------------------------------------------------------------------------
// Sampling assembly.

Status BuildSamplingParams(const ChatCompletionRpc& request,
                           const sampling::SamplingParams& defaults,
                           TokenId max_token_id,
                           std::uint32_t fallback_max_tokens,
                           sampling::SamplingParams* out);
Status BuildSamplingParams(const TextCompletionRpc& request,
                           const sampling::SamplingParams& defaults,
                           TokenId max_token_id,
                           std::uint32_t fallback_max_tokens,
                           sampling::SamplingParams* out);

}  // namespace inferx::server::openai

#endif  // INFERX_SERVER_HTTP_OPENAI_FORMAT_H_
