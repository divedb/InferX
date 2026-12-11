#ifndef INFERX_SERVER_HTTP_COMPLETION_HANDLER_H_
#define INFERX_SERVER_HTTP_COMPLETION_HANDLER_H_

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/strings/str_cat.h"
#include "async_simple/coro/Lazy.h"
#include "inferx/core/logging.h"
#include "inferx/sampling/sampling_params.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"
#include "openai_format.h"
#include "respond.h"
#include "task_poster.h"
#include "inferx/engine/inference_service.h"
#include "server/server_state.h"
#include "server/serving_types.h"
#include "server/tokenizer_pool.h"

namespace inferx::server::http {

using cinatra::coro_http_connection;
using cinatra::coro_http_request;
using cinatra::coro_http_response;

namespace cin = ::cinatra;

/// \brief What the completion flow needs: the collaborators and knobs
///        shared by /v1/chat/completions and /v1/completions.
struct CompletionDeps {
  /// Admission + drain coordination (must be non-null).
  ServerState* state = nullptr;
  /// Prompt encode + per-thread decode (must be non-null).
  TokenizerPool* tokenizers = nullptr;
  /// Inference service; the completion routes are registered only when
  /// this is non-null (BuildRoutes, decision F) — the flow assumes it.
  InferenceService* engine = nullptr;
  /// Name reported in responses when the request omits `model`.
  std::string served_model_name;
  /// Request sampling defaults merged over the checkpoint's
  /// generation config.
  sampling::SamplingParams default_sampling;
  /// Vocabulary metadata from the tokenizer pool.
  VocabInfo vocab;
  /// Completions max_tokens default when both the request and the
  /// checkpoint are silent.
  std::uint32_t default_completion_max_tokens = 16;
};

// ---------------------------------------------------------------------------
// Internal helpers (completion-specific; inline in this header).

/// \brief Decodes a token batch with the calling thread's decode
///        tokenizer (skip_special_tokens = true). Returns "" on
///        tokenizer failure (logged).
inline std::string DecodeTokens(TokenizerPool* tokenizers,
                                const std::vector<TokenId>& tokens) {
  auto tokenizer = tokenizers->DecodeTokenizerForCurrentThread();
  if (!tokenizer.ok()) {
    INFERX_LOG(ERROR) << "decode tokenizer unavailable: "
                      << tokenizer.status();
    return {};
  }
  return (*tokenizer)->Decode(tokens, /*skip_special_tokens=*/true);
}

inline openai::Usage MakeUsage(const CompletionResult& result) {
  return openai::Usage{result.prompt_tokens, result.completion_tokens,
                       result.prompt_tokens + result.completion_tokens};
}

/// One SSE frame: `data: <payload>\n\n` (chunked framing is added by
/// the connection writer).
inline std::string SseFrame(std::string payload) {
  return "data: " + std::move(payload) + "\n\n";
}

/// Writes the terminal SSE frames: the finish chunk (id/model/created +
/// finish_reason), then the usage chunk when stream_options asked for it.
template <typename Chunk>
async_simple::coro::Lazy<void> WriteFinishFrames(
    Chunk chunk, const RequestMeta& meta, const CompletionResult& result,
    bool include_usage, coro_http_connection* conn) {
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

// ---------------------------------------------------------------------------
// The shared completion flow.

/// \brief parse → admit → encode → submit → consume stream: the body of
///        /v1/chat/completions and /v1/completions. \p Rpc is
///        openai::ChatCompletionRpc or openai::TextCompletionRpc.
///
/// Everything after the engine Submit lives in this coroutine's frame —
/// it IS the per-request session state.
template <typename Rpc>
async_simple::coro::Lazy<void> RunCompletionFlow(
    const CompletionDeps& deps, coro_http_request& request,
    coro_http_response& response) {
  constexpr bool kIsChat = std::is_same_v<Rpc, openai::ChatCompletionRpc>;

  // 1. Parse (plain JSON errors answer 400 before anything else).
  auto rpc = ParseRpc<Rpc>(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }

  // 2. Admit (drain-aware inflight slot, held for the whole request).
  ServerState::Guard guard(*deps.state, /*gated=*/true);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  // 3. Sampling params from VocabInfo (no tokenizer needed).
  sampling::SamplingParams params;
  if (Status status = openai::BuildSamplingParams(
          *rpc, deps.default_sampling, deps.vocab.max_token_id,
          deps.default_completion_max_tokens, &params);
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
  auto prompt_tokens =
      co_await deps.tokenizers->EncodeAsync(std::move(job), poster);
  if (!prompt_tokens.ok()) {
    SetError(response, EncodeErrorStatus(prompt_tokens.status()),
             prompt_tokens.status());
    co_return;
  }

  if (deps.vocab.model_max_len > 0) {
    const std::int64_t needed =
        static_cast<std::int64_t>(prompt_tokens->size()) +
        static_cast<std::int64_t>(params.max_tokens);
    if (needed > deps.vocab.model_max_len) {
      SetError(response, cin::status_type::bad_request,
               InvalidArgumentError("prompt (", prompt_tokens->size(),
                                     " tokens) + max_tokens (",
                                     params.max_tokens,
                                     ") exceeds the model context length (",
                                     deps.vocab.model_max_len, ")"));
      co_return;
    }
  }

  // 5. Submit to the engine. Everything after this point is per-request
  //    session state living in this coroutine frame.
  const RequestId id = deps.engine->AllocateId();
  const RequestMeta meta{
      .id = absl::StrCat(kIsChat ? "chatcmpl-" : "cmpl-", id),
      .model = rpc->model.empty() ? deps.served_model_name : rpc->model,
      .created = NowUnixSeconds(),
  };
  GenerateRequest generate;
  generate.id = id;
  generate.prompt_tokens = std::move(*prompt_tokens);
  generate.sampling = std::move(params);
  auto stream = deps.engine->Submit(std::move(generate), poster);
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
    // Chunked framing: without this the response head would carry the
    // default status body ("200 OK") plus a Content-Length, and the
    // chunked frames after it would be discarded by clients (the
    // library's own file-serving path sets the same flag).
    response.set_format_type(cin::format_type::chunked);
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
      std::string delta = DecodeTokens(deps.tokenizers, event->tokens);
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
    result.text = DecodeTokens(deps.tokenizers, output);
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
// The endpoint handlers.

/// \brief /v1/chat/completions and /v1/completions, one class
///        template: Handle runs the shared flow for its Rpc type.
template <typename Rpc>
class CompletionHttpHandler : public HttpHandler {
 public:
  explicit CompletionHttpHandler(CompletionDeps deps)
      : deps_(std::move(deps)) {}

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override {
    co_return co_await RunCompletionFlow<Rpc>(deps_, request, response);
  }

 private:
  CompletionDeps deps_;
};

using ChatCompletionsHttpHandler =
    CompletionHttpHandler<openai::ChatCompletionRpc>;
using TextCompletionsHttpHandler =
    CompletionHttpHandler<openai::TextCompletionRpc>;

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_COMPLETION_HANDLER_H_
