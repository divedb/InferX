#include "http/handlers.h"

#include <chrono>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "asio.hpp"
#include "json/json.h"

#include "http/openai_format.h"
#include "inferx/core/logging.h"
#include "server/engine_core.h"
#include "server/server_state.h"
#include "server/tokenizer_pool.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

namespace {

std::int64_t NowUnixSeconds() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

/// Fills a plain JSON response in place.
void SetJson(coro_http_response& response, cin::status_type status,
             std::string body) {
  response.set_status(status);
  response.add_header("Content-Type", "application/json");
  response.set_content(std::move(body));
}

void SetError(coro_http_response& response, cin::status_type status,
              const Status& error) {
  SetJson(response, status,
          openai::ErrorBody(error.message(),
                            status == cin::status_type::bad_request
                                ? "invalid_request_error"
                                : "server_error",
                            ""));
}

void SetOverloaded(coro_http_response& response) {
  SetJson(response, cin::status_type::service_unavailable,
          openai::ErrorBody("server overloaded", "server_error", ""));
  response.add_header("Retry-After", "1");
}

/// Engine-side errors → HTTP status (sampling/queue/abort classes).
cin::status_type HttpCodeFor(const Status& status) {
  switch (status.code()) {
    case absl::StatusCode::kInvalidArgument:
      return cin::status_type::bad_request;
    case absl::StatusCode::kResourceExhausted:
      return cin::status_type::too_many_requests;
    case absl::StatusCode::kUnavailable:
    case absl::StatusCode::kCancelled:
      return cin::status_type::service_unavailable;
    default:
      return cin::status_type::internal_server_error;
  }
}

/// Encode-phase errors: queue-full answers 503, everything else is a bad
/// request (docs/server_design.md error table).
cin::status_type EncodeErrorStatus(const Status& status) {
  return status.code() == absl::StatusCode::kResourceExhausted
             ? cin::status_type::service_unavailable
             : cin::status_type::bad_request;
}

/// TaskPoster over the connection's coro_io executor: schedule() maps to
/// post; post_after arms an asio steady_timer on the same executor (the
/// executor's delayed schedule is private, so go through its asio handle,
/// which is public). Both outlive the request (owned by the server's
/// io_context pool).
TaskPoster MakeTaskPoster(cin::coro_http_connection* conn) {
  auto* executor = conn->get_executor();
  auto asio_executor = executor->get_asio_executor();
  TaskPoster poster;
  poster.post = [executor](std::function<void()> fn) {
    executor->schedule(std::move(fn));
  };
  poster.post_after = [asio_executor](std::function<void()> fn,
                                      double delay_seconds) {
    auto timer = std::make_shared<asio::steady_timer>(
        asio_executor,
        std::chrono::round<asio::steady_timer::duration>(
            std::chrono::duration<double>(delay_seconds)));
    timer->async_wait([timer, fn = std::move(fn)](const std::error_code& ec) {
      if (!ec) fn();
    });
  };
  return poster;
}

openai::Usage MakeUsage(const CompletionResult& result) {
  return openai::Usage{result.prompt_tokens, result.completion_tokens,
                       result.prompt_tokens + result.completion_tokens};
}

/// One SSE frame: `data: <payload>\n\n` (chunked framing is added by the
/// connection writer).
std::string SseFrame(std::string payload) {
  return "data: " + std::move(payload) + "\n\n";
}

/// Writes the terminal SSE frames: the finish chunk (id/model/created +
/// finish_reason), then the usage chunk when stream_options asked for it.
template <typename Chunk>
async_simple::coro::Lazy<void> WriteFinishFrames(
    Chunk chunk, const RequestMeta& meta, const CompletionResult& result,
    bool include_usage, cin::coro_http_connection* conn) {
  chunk.id = meta.id;
  chunk.model = meta.model;
  chunk.created = meta.created;
  if (!co_await conn->write_chunked(SseFrame(openai::ToJson(chunk)))) {
    co_return;
  }
  if (!include_usage) {
    co_return;
  }
  Chunk usage_chunk;
  usage_chunk.id = meta.id;
  usage_chunk.model = meta.model;
  usage_chunk.created = meta.created;
  usage_chunk.usage = MakeUsage(result);
  co_await conn->write_chunked(SseFrame(openai::ToJson(usage_chunk)));
}

template <typename Rpc>
StatusOr<Rpc> ParseRpc(std::string_view body) {
  if constexpr (std::is_same_v<Rpc, openai::ChatCompletionRpc>) {
    return openai::ParseChatCompletion(body);
  } else {
    return openai::ParseTextCompletion(body);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Lifecycle

Handlers::Handlers(ServerConfig config, TokenizerPool* tokenizers,
                   EngineCore* engine, std::string served_model_name,
                   sampling::SamplingParams default_sampling,
                   ServerState& state)
    : config_(std::move(config)),
      tokenizers_(tokenizers),
      engine_(engine),
      served_model_name_(std::move(served_model_name)),
      default_sampling_(std::move(default_sampling)),
      vocab_(tokenizers_->vocab_info()),
      state_(state) {}

std::string Handlers::DecodeTokens(const std::vector<TokenId>& tokens) {
  auto tokenizer = tokenizers_->DecodeTokenizerForCurrentThread();
  if (!tokenizer.ok()) {
    INFERX_LOG(ERROR) << "decode tokenizer unavailable: "
                      << tokenizer.status();
    return {};
  }
  return (*tokenizer)->Decode(tokens, /*skip_special_tokens=*/true);
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions and /v1/completions

async_simple::coro::Lazy<void> Handlers::Chat(coro_http_request& request,
                                              coro_http_response& response) {
  co_await RunCompletion<openai::ChatCompletionRpc>(request, response);
}

async_simple::coro::Lazy<void> Handlers::Text(coro_http_request& request,
                                              coro_http_response& response) {
  co_await RunCompletion<openai::TextCompletionRpc>(request, response);
}

template <typename Rpc>
async_simple::coro::Lazy<void> Handlers::RunCompletion(
    coro_http_request& request, coro_http_response& response) {
  constexpr bool kIsChat =
      std::is_same_v<Rpc, openai::ChatCompletionRpc>;

  // 1. Parse (plain JSON errors answer 400 before anything else).
  auto rpc = ParseRpc<Rpc>(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }

  if (engine_ == nullptr) {
    SetJson(response, cin::status_type::service_unavailable,
            openai::ErrorBody("engine not available", "server_error", ""));
    co_return;
  }

  // 2. Admit (drain-aware inflight slot, held for the whole request).
  ServerState::Guard guard(state_, /*gated=*/true);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  // 3. Sampling params from VocabInfo (no tokenizer needed).
  sampling::SamplingParams params;
  if (Status status = openai::BuildSamplingParams(
          *rpc, default_sampling_, vocab_.max_token_id,
          config_.default_completion_max_tokens, &params);
      !status.ok()) {
    SetError(response, cin::status_type::bad_request, status);
    co_return;
  }

  // 4. Encode: chat renders the template (no special tokens), plain
  //    prompts add them. Suspends the coroutine until a pool worker
  //    finishes; resumes on this IO loop.
  EncodeJob job;
  if constexpr (kIsChat) {
    job.messages_json = std::move(rpc->messages_json);
    job.chat_options.add_generation_prompt = true;
    job.chat_options.tools_json = std::move(rpc->tools_json);
  } else {
    job.text = std::move(rpc->prompt);
  }
  TaskPoster poster = MakeTaskPoster(request.get_conn());
  auto prompt_tokens = co_await tokenizers_->EncodeAsync(std::move(job),
                                                         poster);
  if (!prompt_tokens.ok()) {
    SetError(response, EncodeErrorStatus(prompt_tokens.status()),
             prompt_tokens.status());
    co_return;
  }

  if (vocab_.model_max_len > 0) {
    const std::int64_t needed =
        static_cast<std::int64_t>(prompt_tokens->size()) +
        static_cast<std::int64_t>(params.max_tokens);
    if (needed > vocab_.model_max_len) {
      SetError(response, cin::status_type::bad_request,
               InvalidArgumentError("prompt (", prompt_tokens->size(),
                                    " tokens) + max_tokens (",
                                    params.max_tokens,
                                    ") exceeds the model context length (",
                                    vocab_.model_max_len, ")"));
      co_return;
    }
  }

  // 5. Submit to the engine. Everything after this point is per-request
  //    session state living in this coroutine frame.
  const RequestId id = engine_->AllocateId();
  const RequestMeta meta{
      .id = absl::StrCat(kIsChat ? "chatcmpl-" : "cmpl-", id),
      .model = rpc->model.empty() ? served_model_name_ : rpc->model,
      .created = NowUnixSeconds(),
  };
  auto stream = engine_->Submit(
      Request(id, std::move(*prompt_tokens), std::move(params)), poster);
  if (!stream.ok()) {
    SetError(response, HttpCodeFor(stream.status()), stream.status());
    co_return;
  }

  CompletionResult result;
  std::uint32_t completion_tokens = 0;
  if (rpc->stream) {
    // 6a. Streaming: SSE headers, then one frame per decoded delta. Every
    //     write is awaited — a slow client suspends this coroutine, a
    //     dead one fails the write and cancels the engine request.
    auto* conn = request.get_conn();
    response.set_delay(true);
    response.set_status(cin::status_type::ok);
    response.add_header("Content-Type", "text/event-stream");
    response.add_header("Cache-Control", "no-cache");
    response.add_header("X-Accel-Buffering", "no");
    if (!co_await conn->begin_chunked()) {
      co_return;
    }

    bool alive = true;
    while (auto event = co_await stream->Next()) {
      if (event->terminal) {
        result.reason = event->reason;
        result.error = event->error;
        result.prompt_tokens =
            static_cast<std::uint32_t>(event->num_prompt_tokens);
        break;
      }
      completion_tokens +=
          static_cast<std::uint32_t>(event->tokens.size());
      // TODO(engine): incremental StreamDetokenizer — until it lands,
      // per-batch decode may split multi-byte UTF-8 across frames.
      std::string delta = DecodeTokens(event->tokens);
      if (!co_await conn->write_chunked(SseFrame(delta))) {
        stream->Cancel();  // Dead connection: stop generating.
        alive = false;
        break;
      }
    }
    if (alive) {
      result.completion_tokens = completion_tokens;
      if (!result.error.ok()) {
        co_await conn->write_chunked(
            SseFrame(openai::ErrorBody(result.error.message(),
                                       "server_error", "")));
      } else {
        const bool include_usage = rpc->stream_options.include_usage;
        if constexpr (kIsChat) {
          openai::ChatChunk chunk;
          chunk.finish_reason = openai::FinishReasonString(result.reason);
          co_await WriteFinishFrames(std::move(chunk), meta, result,
                                     include_usage, conn);
        } else {
          openai::CompletionChunk chunk;
          chunk.finish_reason = openai::FinishReasonString(result.reason);
          co_await WriteFinishFrames(std::move(chunk), meta, result,
                                     include_usage, conn);
        }
      }
      co_await conn->write_chunked(SseFrame("[DONE]"));
      co_await conn->end_chunked();
    }
  } else {
    // 6b. Buffered: collect token ids, decode once, answer JSON.
    std::vector<TokenId> output;
    while (auto event = co_await stream->Next()) {
      if (event->terminal) {
        result.reason = event->reason;
        result.error = event->error;
        result.prompt_tokens =
            static_cast<std::uint32_t>(event->num_prompt_tokens);
        break;
      }
      output.insert(output.end(), event->tokens.begin(),
                    event->tokens.end());
    }
    result.completion_tokens = static_cast<std::uint32_t>(output.size());
    result.text = DecodeTokens(output);
    if (result.error.ok()) {
      SetJson(response, cin::status_type::ok,
              kIsChat ? openai::FormatChatResponse(result, meta)
                      : openai::FormatCompletionResponse(result, meta));
    } else {
      SetError(response, HttpCodeFor(result.error), result.error);
    }
  }
  co_return;
}

// ---------------------------------------------------------------------------
// POST /v1/tokenize

async_simple::coro::Lazy<void> Handlers::Tokenize(
    coro_http_request& request, coro_http_response& response) {
  auto rpc = openai::ParseTokenizeRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  if (state_.draining()) {
    SetOverloaded(response);
    co_return;
  }

  ServerState::Guard guard(state_, /*gated=*/false);

  EncodeJob job;
  job.text = std::move(rpc->text);
  job.messages_json = std::move(rpc->messages_json);
  job.encode_options.add_special_tokens = rpc->add_special_tokens;
  TaskPoster poster = MakeTaskPoster(request.get_conn());
  auto tokens =
      co_await tokenizers_->EncodeAsync(std::move(job), poster);
  if (!tokens.ok()) {
    SetError(response, EncodeErrorStatus(tokens.status()), tokens.status());
    co_return;
  }

  TokenizeResult result;
  result.tokens = std::move(*tokens);
  result.count = static_cast<std::uint32_t>(result.tokens.size());
  const std::string json = openai::FormatTokenizeResponse(result);
  INFERX_LOG(INFO) << "tokenize response body: " << json;
  SetJson(response, cin::status_type::ok, json);
  co_return;
}
// ---------------------------------------------------------------------------
// POST /v1/detokenize (synchronous: per-thread decode tokenizer)

async_simple::coro::Lazy<void> Handlers::Detokenize(
    coro_http_request& request, coro_http_response& response) {
  auto rpc = openai::ParseDetokenizeRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  auto tokenizer = tokenizers_->DecodeTokenizerForCurrentThread();
  if (!tokenizer.ok()) {
    SetError(response, cin::status_type::internal_server_error,
             tokenizer.status());
    co_return;
  }
  DetokenizeResult result;
  result.text =
      (*tokenizer)->Decode(rpc->tokens, /*skip_special_tokens=*/true);
  SetJson(response, cin::status_type::ok,
          openai::FormatDetokenizeResponse(result));
  co_return;
}

// ---------------------------------------------------------------------------
// POST /v1/embeddings

async_simple::coro::Lazy<void> Handlers::Embedding(
    coro_http_request& request, coro_http_response& response) {
  if (engine_ == nullptr) {
    SetJson(response, cin::status_type::not_found,
            openai::ErrorBody("embeddings not supported by this model",
                              "invalid_request_error", ""));
    co_return;
  }
  auto rpc = openai::ParseEmbeddingRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  ServerState::Guard guard(state_, /*gated=*/true);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  EncodeJob job;
  job.text = std::move(rpc->input);
  TaskPoster poster = MakeTaskPoster(request.get_conn());
  auto prompt_tokens = co_await tokenizers_->EncodeAsync(std::move(job),
                                                         poster);
  if (!prompt_tokens.ok()) {
    SetError(response, EncodeErrorStatus(prompt_tokens.status()),
             prompt_tokens.status());
    co_return;
  }

  const RequestId id = engine_->AllocateId();
  const RequestMeta meta{
      .id = absl::StrCat("embd-", id),
      .model = rpc->model.empty() ? served_model_name_ : rpc->model,
      .created = NowUnixSeconds(),
  };
  auto stream = engine_->Submit(Request(id, std::move(*prompt_tokens)),
                                poster);
  if (!stream.ok()) {
    SetError(response, HttpCodeFor(stream.status()), stream.status());
    co_return;
  }

  Status error = OkStatus();
  EmbeddingResult result;
  while (auto event = co_await stream->Next()) {
    if (event->terminal) {
      error = event->error;
      result.embedding = std::move(event->embedding);
      result.prompt_tokens =
          static_cast<std::uint32_t>(event->num_prompt_tokens);
      break;
    }
  }
  if (!error.ok()) {
    SetError(response, HttpCodeFor(error), error);
    co_return;
  }
  SetJson(response, cin::status_type::ok,
          openai::FormatEmbeddingResponse(result, meta));
  co_return;
}

// ---------------------------------------------------------------------------
// GET /v1/models, /health, /metrics

void Handlers::Models(coro_http_request&, coro_http_response& response) {
  SetJson(response, cin::status_type::ok,
          openai::ModelsJson(served_model_name_, NowUnixSeconds()));
}

void Handlers::Health(coro_http_request&, coro_http_response& response) {
  const bool running = !state_.draining();
  response.set_status(running ? cin::status_type::ok
                              : cin::status_type::service_unavailable);
  response.add_header("Content-Type", "application/json");
  response.set_content(running ? R"({"status":"ok"})"
                               : R"({"status":"draining"})");
}

void Handlers::Metrics(coro_http_request&, coro_http_response& response) {
  Json::Value body;
  Json::Value server;
  server["inflight"] = static_cast<Json::UInt64>(state_.inflight());
  body["server"] = server;
  SetJson(response, cin::status_type::ok,
          Json::writeString(Json::StreamWriterBuilder{}, body));
}

}  // namespace inferx::server::http
