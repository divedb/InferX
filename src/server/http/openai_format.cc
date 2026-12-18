#include "http/openai_format.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <limits>
#include <utility>

#include "absl/strings/str_cat.h"
#include "json/json.h"
#include "inferx/engine/request_types.h"

namespace inferx::server::openai {

namespace {

// ---------------------------------------------------------------------------
// jsoncpp helpers.

StatusOr<Json::Value> ParseBody(std::string_view body) {
  Json::CharReaderBuilder builder;
  builder["collectComments"] = false;
  std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
  Json::Value root;
  std::string errors;
  if (!reader->parse(body.data(), body.data() + body.size(), &root,
                     &errors)) {
    return InvalidArgumentError("invalid JSON body: ", errors);
  }
  if (!root.isObject()) {
    return InvalidArgumentError("request body must be a JSON object");
  }
  return root;
}

std::string DumpJson(const Json::Value& value) {
  Json::StreamWriterBuilder builder;
  builder["commentStyle"] = "None";
  builder["indentation"] = "";
  builder["emitUTF8"] = true;
  return Json::writeString(builder, value);
}

Status CheckKeys(const Json::Value& root,
                 std::initializer_list<const char*> known,
                 std::initializer_list<const char*> unsupported) {
  const auto members = root.getMemberNames();
  for (const auto& member : members) {
    bool recognized = false;
    for (const char* key : known) {
      if (member == key) {
        recognized = true;
        break;
      }
    }
    if (recognized) continue;
    for (const char* key : unsupported) {
      if (member == key) {
        return InvalidArgumentError(
            "unsupported field '", member,
            "' (not implemented in this server)");
      }
    }
    return InvalidArgumentError("unknown field '", member, "'");
  }
  return OkStatus();
}

StatusOr<float> ReadFloat(const Json::Value& root, const char* key) {
  const Json::Value& value = root[key];
  if (!value.isNumeric()) {
    return InvalidArgumentError("field '", key, "' must be a number");
  }
  return static_cast<float>(value.asDouble());
}

StatusOr<std::uint32_t> ReadUInt32(const Json::Value& root, const char* key) {
  const Json::Value& value = root[key];
  if (!value.isIntegral()) {
    return InvalidArgumentError("field '", key, "' must be an integer");
  }
  const Json::Int64 raw = value.asInt64();
  if (raw < 0 || raw > std::numeric_limits<std::uint32_t>::max()) {
    return InvalidArgumentError("field '", key, "' is out of range");
  }
  return static_cast<std::uint32_t>(raw);
}

StatusOr<std::int64_t> ReadInt64(const Json::Value& root, const char* key) {
  const Json::Value& value = root[key];
  if (!value.isIntegral()) {
    return InvalidArgumentError("field '", key, "' must be an integer");
  }
  return value.asInt64();
}

Status ReadBool(const Json::Value& root, const char* key, bool* out) {
  const Json::Value& value = root[key];
  if (!value.isBool()) {
    return InvalidArgumentError("field '", key, "' must be a boolean");
  }
  *out = value.asBool();
  return OkStatus();
}

Status ReadString(const Json::Value& root, const char* key, std::string* out) {
  const Json::Value& value = root[key];
  if (!value.isString()) {
    return InvalidArgumentError("field '", key, "' must be a string");
  }
  *out = value.asString();
  return OkStatus();
}

Status ReadStop(const Json::Value& root, std::vector<std::string>* strings,
                std::vector<std::int32_t>* ids) {
  if (!root.isMember("stop")) return OkStatus();
  const Json::Value& value = root["stop"];
  if (value.isString()) {
    strings->push_back(value.asString());
    return OkStatus();
  }
  if (value.isIntegral()) {
    ids->push_back(static_cast<std::int32_t>(value.asInt()));
    return OkStatus();
  }
  if (!value.isArray()) {
    return InvalidArgumentError("field 'stop' must be a string, integer, "
                                "or array of those");
  }
  for (const auto& item : value) {
    if (item.isString()) {
      strings->push_back(item.asString());
    } else if (item.isIntegral()) {
      ids->push_back(static_cast<std::int32_t>(item.asInt()));
    } else {
      return InvalidArgumentError(
          "field 'stop' entries must be strings or integers");
    }
  }
  return OkStatus();
}

Status ReadLogitBias(const Json::Value& root,
                     std::optional<std::map<std::int32_t, float>>* out) {
  if (!root.isMember("logit_bias")) return OkStatus();
  const Json::Value& value = root["logit_bias"];
  if (!value.isObject()) {
    return InvalidArgumentError("field 'logit_bias' must be an object");
  }
  std::map<std::int32_t, float> bias;
  const auto members = value.getMemberNames();
  for (const auto& key : members) {
    char* end = nullptr;
    const long id = std::strtol(key.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || id < 0) {
      return InvalidArgumentError("field 'logit_bias' keys must be token "
                                  "ids");
    }
    if (!value[key].isNumeric()) {
      return InvalidArgumentError("field 'logit_bias' values must be "
                                  "numbers");
    }
    bias[static_cast<std::int32_t>(id)] =
        static_cast<float>(value[key].asDouble());
  }
  *out = std::move(bias);
  return OkStatus();
}

void ReadStreamOptions(const Json::Value& root, StreamOptions* out) {
  if (!root.isMember("stream_options")) return;
  const Json::Value& value = root["stream_options"];
  if (value.isObject() && value.isMember("include_usage") &&
      value["include_usage"].isBool()) {
    out->include_usage = value["include_usage"].asBool();
  }
}

template <typename Request>
Status ApplySamplingFields(const Json::Value& root, Request* request) {
  if (root.isMember("temperature")) {
    INFERX_ASSIGN_OR_RETURN(request->temperature,
                            ReadFloat(root, "temperature"));
  }
  if (root.isMember("top_p")) {
    INFERX_ASSIGN_OR_RETURN(request->top_p, ReadFloat(root, "top_p"));
  }
  if (root.isMember("top_k")) {
    INFERX_ASSIGN_OR_RETURN(request->top_k, ReadInt64(root, "top_k"));
  }
  if (root.isMember("min_p")) {
    INFERX_ASSIGN_OR_RETURN(request->min_p, ReadFloat(root, "min_p"));
  }
  if (root.isMember("repetition_penalty")) {
    INFERX_ASSIGN_OR_RETURN(request->repetition_penalty,
                            ReadFloat(root, "repetition_penalty"));
  }
  if (root.isMember("presence_penalty")) {
    INFERX_ASSIGN_OR_RETURN(request->presence_penalty,
                            ReadFloat(root, "presence_penalty"));
  }
  if (root.isMember("frequency_penalty")) {
    INFERX_ASSIGN_OR_RETURN(request->frequency_penalty,
                            ReadFloat(root, "frequency_penalty"));
  }
  if (root.isMember("max_tokens") && root.isMember("max_completion_tokens")) {
    return InvalidArgumentError(
        "fields 'max_tokens' and 'max_completion_tokens' are mutually "
        "exclusive");
  }
  if (root.isMember("max_tokens")) {
    INFERX_ASSIGN_OR_RETURN(request->max_tokens,
                            ReadUInt32(root, "max_tokens"));
  }
  if (root.isMember("max_completion_tokens")) {
    INFERX_ASSIGN_OR_RETURN(request->max_tokens,
                            ReadUInt32(root, "max_completion_tokens"));
  }
  if (root.isMember("min_tokens")) {
    INFERX_ASSIGN_OR_RETURN(request->min_tokens,
                            ReadUInt32(root, "min_tokens"));
  }
  if (root.isMember("seed")) {
    INFERX_ASSIGN_OR_RETURN(auto seed_val, ReadInt64(root, "seed"));
    request->seed = static_cast<std::uint64_t>(seed_val);
  }
  if (root.isMember("ignore_eos")) {
    bool val = false;
    INFERX_RETURN_IF_ERROR(ReadBool(root, "ignore_eos", &val));
    request->ignore_eos = val;
  }
  INFERX_RETURN_IF_ERROR(ReadStop(root, &request->stop_strings,
                                  &request->stop_token_ids));
  if (root.isMember("stop_token_ids")) {
    const Json::Value& value = root["stop_token_ids"];
    if (!value.isArray()) {
      return InvalidArgumentError("field 'stop_token_ids' must be an array");
    }
    for (const auto& item : value) {
      if (!item.isIntegral()) {
        return InvalidArgumentError(
            "field 'stop_token_ids' entries must be integers");
      }
      request->stop_token_ids.push_back(
          static_cast<std::int32_t>(item.asInt()));
    }
  }
  INFERX_RETURN_IF_ERROR(ReadLogitBias(root, &request->logit_bias));
  if (root.isMember("stream")) {
    INFERX_RETURN_IF_ERROR(ReadBool(root, "stream", &request->stream));
  }
  ReadStreamOptions(root, &request->stream_options);
  if (root.isMember("user")) {
    INFERX_RETURN_IF_ERROR(ReadString(root, "user", &request->user));
  }
  return OkStatus();
}

StatusOr<std::string> ReadMessageContent(const Json::Value& content) {
  if (content.isString()) return content.asString();
  if (!content.isArray()) {
    return InvalidArgumentError(
        "message 'content' must be a string or an array of text parts");
  }
  std::string text;
  for (const auto& part : content) {
    if (!part.isObject() || !part.isMember("type") ||
        part["type"].asString() != "text" || !part.isMember("text") ||
        !part["text"].isString()) {
      return InvalidArgumentError(
          "message content parts support only {\"type\":\"text\"}");
    }
    text += part["text"].asString();
  }
  return text;
}

Status ValidateTokenIds(const std::vector<std::int32_t>& ids,
                        const std::string& field, TokenId max_token_id) {
  for (const std::int32_t id : ids) {
    if (id < 0 || id > max_token_id) {
      return InvalidArgumentError("field '", field, "' contains token id ",
                                  id, " outside the vocabulary [0, ",
                                  max_token_id, "]");
    }
  }
  return OkStatus();
}

template <typename Request>
Status BuildSamplingParamsImpl(const Request& request,
                               const sampling::SamplingParams& defaults,
                               TokenId max_token_id,
                               std::uint32_t fallback_max_tokens,
                               sampling::SamplingParams* out) {
  *out = defaults;
  if (request.temperature) out->temperature = *request.temperature;
  if (request.top_p) out->top_p = *request.top_p;
  if (request.top_k) {
    if (*request.top_k < 0) {
      return InvalidArgumentError("field 'top_k' must be >= 0");
    }
    out->top_k = static_cast<std::uint32_t>(*request.top_k);
  }
  if (request.min_p) out->min_p = *request.min_p;
  if (request.repetition_penalty)
    out->repetition_penalty = *request.repetition_penalty;
  if (request.presence_penalty)
    out->presence_penalty = *request.presence_penalty;
  if (request.frequency_penalty)
    out->frequency_penalty = *request.frequency_penalty;
  if (request.max_tokens) out->max_tokens = *request.max_tokens;
  if (out->max_tokens == 0) out->max_tokens = fallback_max_tokens;
  if (request.min_tokens) out->min_tokens = *request.min_tokens;
  if (request.seed) out->seed = *request.seed;
  if (request.ignore_eos) out->ignore_eos = *request.ignore_eos;
  for (const auto& stop : request.stop_strings) {
    out->stop_strings.push_back(stop);
  }
  for (const auto& id : request.stop_token_ids) {
    out->stop_token_ids.push_back(id);
  }
  if (request.logit_bias) out->logit_bias = *request.logit_bias;

  INFERX_RETURN_IF_ERROR(
      ValidateTokenIds(out->stop_token_ids, "stop", max_token_id));
  for (const auto& [id, bias] : out->logit_bias) {
    if (id < 0 || id > max_token_id) {
      return InvalidArgumentError("field 'logit_bias' contains token id ", id,
                                  " outside the vocabulary [0, ", max_token_id,
                                  "]");
    }
    if (!(bias == -std::numeric_limits<float>::infinity()) &&
        !std::isfinite(bias)) {
      return InvalidArgumentError(
          "field 'logit_bias' values must be finite or -infinity");
    }
  }
  INFERX_RETURN_IF_ERROR(out->Validate());
  return OkStatus();
}

}  // namespace

// ---------------------------------------------------------------------------
// Parsing.

StatusOr<ChatCompletionRpc> ParseChatCompletion(std::string_view body) {
  INFERX_ASSIGN_OR_RETURN(Json::Value root, ParseBody(body));
  INFERX_RETURN_IF_ERROR(CheckKeys(
      root,
      {"model", "messages", "temperature", "top_p", "top_k", "min_p",
       "repetition_penalty", "presence_penalty", "frequency_penalty",
       "max_tokens", "max_completion_tokens", "min_tokens", "seed",
       "ignore_eos", "stop", "stop_token_ids", "logit_bias", "stream",
       "stream_options", "tools", "tool_choice", "user"},
      {"logprobs", "top_logprobs", "n", "echo", "suffix", "best_of",
       "function_call", "functions"}));

  ChatCompletionRpc request;
  if (root.isMember("model")) {
    INFERX_RETURN_IF_ERROR(ReadString(root, "model", &request.model));
  }
  if (!root.isMember("messages") || !root["messages"].isArray()) {
    return InvalidArgumentError(
        "field 'messages' is required and must be an array");
  }
  for (const auto& message : root["messages"]) {
    if (!message.isObject() || !message.isMember("role") ||
        !message["role"].isString()) {
      return InvalidArgumentError(
          "each message must be an object with a string 'role'");
    }
    ChatMessage parsed;
    parsed.role = message["role"].asString();
    if (message.isMember("content")) {
      INFERX_ASSIGN_OR_RETURN(parsed.content,
                              ReadMessageContent(message["content"]));
    }
    request.messages.push_back(std::move(parsed));
  }
  if (request.messages.empty()) {
    return InvalidArgumentError("field 'messages' must not be empty");
  }
  request.messages_json = DumpJson(root["messages"]);
  if (root.isMember("tools")) {
    if (!root["tools"].isArray()) {
      return InvalidArgumentError("field 'tools' must be an array");
    }
    request.tools_json = DumpJson(root["tools"]);
  }
  if (root.isMember("tool_choice")) {
    request.tool_choice_json = DumpJson(root["tool_choice"]);
  }
  INFERX_RETURN_IF_ERROR(ApplySamplingFields(root, &request));
  return request;
}

StatusOr<TextCompletionRpc> ParseTextCompletion(std::string_view body) {
  INFERX_ASSIGN_OR_RETURN(Json::Value root, ParseBody(body));
  INFERX_RETURN_IF_ERROR(CheckKeys(
      root,
      {"model", "prompt", "temperature", "top_p", "top_k", "min_p",
       "repetition_penalty", "presence_penalty", "frequency_penalty",
       "max_tokens", "max_completion_tokens", "min_tokens", "seed",
       "ignore_eos", "stop", "stop_token_ids", "logit_bias", "stream",
       "stream_options", "user"},
      {"logprobs", "top_logprobs", "n", "echo", "suffix", "best_of"}));

  TextCompletionRpc request;
  if (root.isMember("model")) {
    INFERX_RETURN_IF_ERROR(ReadString(root, "model", &request.model));
  }
  if (!root.isMember("prompt")) {
    return InvalidArgumentError("field 'prompt' is required");
  }
  const Json::Value& prompt = root["prompt"];
  if (prompt.isString()) {
    request.prompt = prompt.asString();
  } else if (prompt.isArray() && prompt.size() == 1 &&
             prompt[0].isString()) {
    request.prompt = prompt[0].asString();
  } else {
    return InvalidArgumentError(
        "field 'prompt' must be a string (batched arrays are not "
        "supported)");
  }
  INFERX_RETURN_IF_ERROR(ApplySamplingFields(root, &request));
  return request;
}

StatusOr<TokenizeRpc> ParseTokenizeRequest(std::string_view body) {
  INFERX_ASSIGN_OR_RETURN(Json::Value root, ParseBody(body));
  INFERX_RETURN_IF_ERROR(CheckKeys(
      root, {"text", "messages", "add_special_tokens", "model"}, {}));

  TokenizeRpc request;
  if (root.isMember("model")) {
    INFERX_RETURN_IF_ERROR(ReadString(root, "model", &request.model));
  }
  const bool has_text = root.isMember("text");
  const bool has_messages = root.isMember("messages");
  if (!has_text && !has_messages) {
    return InvalidArgumentError(
        "either 'text' or 'messages' is required");
  }
  if (has_text && has_messages) {
    return InvalidArgumentError(
        "'text' and 'messages' are mutually exclusive");
  }
  bool add_special_tokens = true;
  if (root.isMember("add_special_tokens")) {
    INFERX_RETURN_IF_ERROR(
        ReadBool(root, "add_special_tokens", &add_special_tokens));
  }
  if (has_text) {
    TextPrompt text;
    INFERX_RETURN_IF_ERROR(ReadString(root, "text", &text.text));
    request.prompt = std::move(text);
  } else {
    if (!root["messages"].isArray()) {
      return InvalidArgumentError("field 'messages' must be an array");
    }
    request.prompt = ChatPrompt{DumpJson(root["messages"])};
  }
  request.encode_options.add_special_tokens = add_special_tokens;
  return request;
}

StatusOr<DetokenizeRpc> ParseDetokenizeRequest(std::string_view body) {
  INFERX_ASSIGN_OR_RETURN(Json::Value root, ParseBody(body));
  INFERX_RETURN_IF_ERROR(CheckKeys(root, {"tokens", "model"}, {}));

  DetokenizeRpc request;
  if (root.isMember("model")) {
    INFERX_RETURN_IF_ERROR(ReadString(root, "model", &request.model));
  }
  if (!root.isMember("tokens") || !root["tokens"].isArray()) {
    return InvalidArgumentError(
        "field 'tokens' is required and must be an array");
  }
  for (const auto& item : root["tokens"]) {
    if (!item.isIntegral()) {
      return InvalidArgumentError(
          "field 'tokens' entries must be integers");
    }
    request.tokens.push_back(static_cast<TokenId>(item.asInt()));
  }
  return request;
}

StatusOr<EmbeddingRpc> ParseEmbeddingRequest(std::string_view body) {
  INFERX_ASSIGN_OR_RETURN(Json::Value root, ParseBody(body));
  INFERX_RETURN_IF_ERROR(CheckKeys(root, {"input", "model"}, {}));

  EmbeddingRpc request;
  if (root.isMember("model")) {
    INFERX_RETURN_IF_ERROR(ReadString(root, "model", &request.model));
  }
  if (!root.isMember("input")) {
    return InvalidArgumentError("field 'input' is required");
  }
  const Json::Value& input = root["input"];
  if (input.isString()) {
    request.input = input.asString();
  } else {
    return InvalidArgumentError(
        "field 'input' must be a string (batched arrays are not supported)");
  }
  return request;
}

// ---------------------------------------------------------------------------
// Formatting — full responses.

std::string FormatChatResponse(const CompletionResult& result,
                               const RequestMeta& meta) {
  Json::Value choice;
  choice["index"] = 0;
  Json::Value message;
  message["role"] = "assistant";
  message["content"] = result.text;
  choice["message"] = message;
  choice["finish_reason"] = FinishReasonString(result.reason);

  Json::Value root;
  root["id"] = meta.id;
  root["object"] = "chat.completion";
  root["created"] = static_cast<Json::Int64>(meta.created);
  root["model"] = meta.model;
  root["choices"].append(choice);
  root["usage"]["prompt_tokens"] = result.prompt_tokens;
  root["usage"]["completion_tokens"] = result.completion_tokens;
  root["usage"]["total_tokens"] = result.prompt_tokens +
                                  result.completion_tokens;
  return DumpJson(root);
}

std::string FormatCompletionResponse(const CompletionResult& result,
                                     const RequestMeta& meta) {
  Json::Value choice;
  choice["index"] = 0;
  choice["text"] = result.text;
  choice["finish_reason"] = FinishReasonString(result.reason);

  Json::Value root;
  root["id"] = meta.id;
  root["object"] = "text_completion";
  root["created"] = static_cast<Json::Int64>(meta.created);
  root["model"] = meta.model;
  root["choices"].append(choice);
  root["usage"]["prompt_tokens"] = result.prompt_tokens;
  root["usage"]["completion_tokens"] = result.completion_tokens;
  root["usage"]["total_tokens"] = result.prompt_tokens +
                                  result.completion_tokens;
  return DumpJson(root);
}

std::string FormatTokenizeResponse(const TokenizeResult& result) {
  Json::Value root;
  Json::Value tokens(Json::arrayValue);
  for (const TokenId id : result.tokens) {
    tokens.append(static_cast<Json::Int>(id));
  }
  root["tokens"] = tokens;
  root["count"] = result.count;
  return DumpJson(root);
}

std::string FormatDetokenizeResponse(const DetokenizeResult& result) {
  Json::Value root;
  root["text"] = result.text;
  return DumpJson(root);
}

std::string FormatEmbeddingResponse(const EmbeddingResult& result,
                                    const RequestMeta& meta) {
  Json::Value embedding(Json::arrayValue);
  for (float v : result.embedding) {
    embedding.append(v);
  }
  Json::Value data;
  data["object"] = "embedding";
  data["embedding"] = embedding;
  data["index"] = 0;

  Json::Value root;
  root["object"] = "list";
  root["data"].append(data);
  root["model"] = meta.model;
  root["usage"]["prompt_tokens"] = result.prompt_tokens;
  root["usage"]["total_tokens"] = result.prompt_tokens;
  return DumpJson(root);
}

// ---------------------------------------------------------------------------
// Formatting — SSE chunk payloads.

std::string ToJson(const ChatChunk& chunk) {
  Json::Value root;
  root["id"] = chunk.id;
  root["object"] = "chat.completion.chunk";
  root["created"] = static_cast<Json::Int64>(chunk.created);
  root["model"] = chunk.model;
  const bool usage_only = chunk.usage != std::nullopt &&
                          chunk.delta_content.empty() &&
                          chunk.finish_reason.empty();
  if (!usage_only) {
    Json::Value delta(Json::objectValue);
    if (!chunk.delta_content.empty()) {
      delta["content"] = chunk.delta_content;
    }
    Json::Value choice;
    choice["index"] = static_cast<Json::UInt>(chunk.index);
    choice["delta"] = delta;
    choice["finish_reason"] = chunk.finish_reason.empty()
                                  ? Json::Value()
                                  : Json::Value(chunk.finish_reason);
    root["choices"].append(choice);
  }
  if (chunk.usage) {
    root["usage"]["prompt_tokens"] = chunk.usage->prompt_tokens;
    root["usage"]["completion_tokens"] = chunk.usage->completion_tokens;
    root["usage"]["total_tokens"] = chunk.usage->total_tokens;
  }
  return DumpJson(root);
}

std::string ToJson(const CompletionChunk& chunk) {
  Json::Value root;
  root["id"] = chunk.id;
  root["object"] = "text_completion";
  root["created"] = static_cast<Json::Int64>(chunk.created);
  root["model"] = chunk.model;
  const bool usage_only = chunk.usage != std::nullopt &&
                          chunk.delta_text.empty() &&
                          chunk.finish_reason.empty();
  if (!usage_only) {
    Json::Value choice;
    choice["index"] = static_cast<Json::UInt>(chunk.index);
    choice["text"] = chunk.delta_text;
    choice["finish_reason"] = chunk.finish_reason.empty()
                                  ? Json::Value()
                                  : Json::Value(chunk.finish_reason);
    root["choices"].append(choice);
  }
  if (chunk.usage) {
    root["usage"]["prompt_tokens"] = chunk.usage->prompt_tokens;
    root["usage"]["completion_tokens"] = chunk.usage->completion_tokens;
    root["usage"]["total_tokens"] = chunk.usage->total_tokens;
  }
  return DumpJson(root);
}

// ---------------------------------------------------------------------------
// Other formatting.

std::string ModelsJson(const std::string& served_model_name,
                       std::int64_t created) {
  Json::Value model;
  model["id"] = served_model_name;
  model["object"] = "model";
  model["created"] = static_cast<Json::Int64>(created);
  model["owned_by"] = "inferx";
  Json::Value root;
  root["object"] = "list";
  root["data"].append(model);
  return DumpJson(root);
}

std::string ErrorBody(std::string_view message, std::string_view type,
                      std::string_view code, std::string_view param) {
  Json::Value error;
  error["message"] = std::string(message);
  error["type"] = std::string(type);
  error["param"] = param.empty() ? Json::Value()
                                 : Json::Value(std::string(param));
  error["code"] = code.empty() ? Json::Value()
                               : Json::Value(std::string(code));
  Json::Value root;
  root["error"] = error;
  return DumpJson(root);
}

std::string FinishReasonString(FinishReason reason) {
  switch (reason) {
    case FinishReason::kStopped: return "stop";
    case FinishReason::kLengthCapped: return "length";
    case FinishReason::kAborted:
    case FinishReason::kError: return "stop";
  }
  return "stop";
}

// ---------------------------------------------------------------------------
// Sampling assembly.

Status BuildSamplingParams(const ChatCompletionRpc& request,
                           const sampling::SamplingParams& defaults,
                           TokenId max_token_id,
                           std::uint32_t fallback_max_tokens,
                           sampling::SamplingParams* out) {
  return BuildSamplingParamsImpl(request, defaults, max_token_id,
                                 fallback_max_tokens, out);
}

Status BuildSamplingParams(const TextCompletionRpc& request,
                           const sampling::SamplingParams& defaults,
                           TokenId max_token_id,
                           std::uint32_t fallback_max_tokens,
                           sampling::SamplingParams* out) {
  return BuildSamplingParamsImpl(request, defaults, max_token_id,
                                 fallback_max_tokens, out);
}

}  // namespace inferx::server::openai
