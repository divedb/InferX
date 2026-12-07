#ifndef INFERX_SERVER_OPENAI_PROTOCOL_H_
#define INFERX_SERVER_OPENAI_PROTOCOL_H_

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "inferx/core/status.h"
#include "inferx/sampling/sampling_params.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx::server::openai {

/// \brief One chat message (role + content). Content parts other than
///        {"type": "text"} are rejected at parse time.
struct ChatMessage {
  std::string role;
  std::string content;
};

struct StreamOptions {
  bool include_usage = false;
};

/// \brief Typed /v1/chat/completions request. Unknown or unsupported
///        fields are rejected at parse time with a named message.
struct ChatCompletionRequest {
  std::string model;                 ///< Echoed back; validated when set.
  std::vector<ChatMessage> messages; ///< Parsed messages (text only).
  /// Exact serialized messages array handed to the chat template (keeps
  /// fields the template may need, e.g. tool calls).
  std::string messages_json;
  /// Serialized tools array; empty when the request carries none.
  std::string tools_json;
  std::string tool_choice_json;      ///< Serialized; empty when unset.

  std::optional<float> temperature;
  std::optional<float> top_p;
  std::optional<std::int64_t> top_k;
  std::optional<float> min_p;
  std::optional<float> repetition_penalty;
  std::optional<float> presence_penalty;
  std::optional<float> frequency_penalty;
  std::optional<std::uint32_t> max_tokens;   ///< max_completion_tokens too.
  std::optional<std::uint32_t> min_tokens;
  std::optional<std::uint64_t> seed;
  std::optional<bool> ignore_eos;
  std::vector<std::string> stop_strings;     ///< From `stop` (strings).
  std::vector<std::int32_t> stop_token_ids;  ///< From `stop` (ints).
  std::optional<std::map<std::int32_t, float>> logit_bias;

  bool stream = false;
  StreamOptions stream_options;
  std::string user;                  ///< Accepted, logged, ignored.
};

/// \brief Typed /v1/completions request (single string prompt). The
///        sampling/stream set mirrors ChatCompletionRequest.
struct CompletionRequest {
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

/// \brief Token usage block.
struct Usage {
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
  std::uint32_t total_tokens = 0;
};

/// \brief Full (non-streaming) chat response.
struct ChatCompletionResponse {
  std::string id;
  std::string model;
  std::int64_t created = 0;
  std::string content;          ///< Single choice (n > 1 unsupported).
  std::string finish_reason;    ///< "stop" | "length" | "" on error.
  Usage usage;
};

/// \brief One streaming chat delta.
struct ChatChunk {
  std::string id;
  std::string model;
  std::int64_t created = 0;
  std::uint32_t index = 0;
  std::string delta_content;    ///< May be empty (finish chunk).
  std::string finish_reason;    ///< Empty until the terminal chunk.
  std::optional<Usage> usage;   ///< Set on the usage chunk when requested.
};

/// \brief Full completions response and chunk (text_completion objects).
struct CompletionResponse {
  std::string id;
  std::string model;
  std::int64_t created = 0;
  std::string text;
  std::string finish_reason;
  Usage usage;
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

// ---- parsing ------------------------------------------------------------

/// \brief Parses and validates a chat completions body (strict: unknown
///        and unsupported keys are errors naming the field).
StatusOr<ChatCompletionRequest> ParseChatCompletion(std::string_view body);

/// \brief Parses and validates a completions body.
StatusOr<CompletionRequest> ParseCompletion(std::string_view body);

// ---- serialization ------------------------------------------------------

/// \brief Complete JSON body for a full chat response.
std::string ToJson(const ChatCompletionResponse& response);
/// \brief One SSE `data:` payload (JSON only, no framing) for a chunk.
std::string ToJson(const ChatChunk& chunk);
std::string ToJson(const CompletionResponse& response);
std::string ToJson(const CompletionChunk& chunk);
/// \brief The `{"object":"list",...}` body for /v1/models.
std::string ModelsJson(const std::string& served_model_name,
                       std::int64_t created);

/// \brief OpenAI-shaped error body: {"error":{message,type,param,code}}.
std::string ErrorBody(std::string_view message, std::string_view type,
                      std::string_view code, std::string_view param = "");

// ---- sampling assembly ----------------------------------------------------

/// \brief Merges request fields over the serving defaults and validates
///        the result, including vocabulary-relative checks (stop/logit
///        ids against the tokenizer's ranges).
///
/// \param request_fields   The parsed request.
/// \param defaults         ServeConfig::default_sampling (already
///                         generation-config merged by the CLI).
/// \param tokenizer        Vocabulary source.
/// \param fallback_max_tokens  ServerConfig::default_completion_max_tokens,
///                         used when both others are zero.
Status BuildSamplingParams(const ChatCompletionRequest& request,
                           const sampling::SamplingParams& defaults,
                           const Tokenizer& tokenizer,
                           std::uint32_t fallback_max_tokens,
                           sampling::SamplingParams* out);
Status BuildSamplingParams(const CompletionRequest& request,
                           const sampling::SamplingParams& defaults,
                           const Tokenizer& tokenizer,
                           std::uint32_t fallback_max_tokens,
                           sampling::SamplingParams* out);

}  // namespace inferx::server::openai

#endif  // INFERX_SERVER_OPENAI_PROTOCOL_H_
