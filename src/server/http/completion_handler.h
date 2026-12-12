#ifndef INFERX_SERVER_HTTP_COMPLETION_HANDLER_H_
#define INFERX_SERVER_HTTP_COMPLETION_HANDLER_H_

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>

#include "absl/strings/str_cat.h"
#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"
#include "openai_format.h"
#include "respond.h"
#include "task_poster.h"
#include "inferx/engine/engine.h"
#include "server/server_state.h"
#include "server/serving_types.h"

namespace inferx::server::http {

using cinatra::coro_http_connection;
using cinatra::coro_http_request;
using cinatra::coro_http_response;

namespace cin = ::cinatra;

/// \brief Protocol-side completion settings: what the handler needs to
///        assemble and format requests. The session logic lives in
///        Engine (docs/server_design.md §5.5).
struct CompletionSettings {
  /// Name reported in responses when the request omits `model`.
  std::string served_model_name;
  /// Request sampling defaults merged over the checkpoint's
  /// generation config.
  sampling::SamplingParams default_sampling;
  /// Vocabulary metadata (sampling validation).
  VocabInfo vocab;
  /// Completions max_tokens default when both the request and the
  /// checkpoint are silent.
  std::uint32_t default_completion_max_tokens = 16;
};

// ---------------------------------------------------------------------------
// Internal helpers (completion-specific; inline in this header).

/// One SSE frame: `data: <payload>\n\n` (chunked framing is added by
/// the connection writer).
inline std::string SseFrame(std::string payload) {
  return "data: " + std::move(payload) + "\n\n";
}

/// Writes the terminal SSE frames: the finish chunk (id/model/created +
/// finish_reason), then the usage chunk when stream_options asked for it.
template <typename Chunk>
async_simple::coro::Lazy<void> WriteFinishFrames(
    Chunk chunk, const RequestMeta& meta, const CompletionEvent& terminal,
    bool include_usage, coro_http_connection* conn) {
  chunk.id = meta.id;
  chunk.model = meta.model;
  chunk.created = meta.created;
  chunk.finish_reason = openai::FinishReasonString(terminal.reason);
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
  usage_chunk.usage = openai::Usage{terminal.prompt_tokens,
                                    terminal.completion_tokens,
                                    terminal.prompt_tokens +
                                        terminal.completion_tokens};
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
// The endpoint handlers.

/// \brief /v1/chat/completions and /v1/completions, one class template:
///        an HTTP adapter over Engine — validate the
///        RPC, admit the session, render events as SSE frames or a
///        buffered JSON response. The engine handles encoding,
///        submission and token delivery.
template <typename Rpc>
class CompletionHttpHandler : public HttpHandler {
 public:
  CompletionHttpHandler(ServerState& state, Engine& engine,
                        CompletionSettings settings)
      : state_(state), engine_(engine), settings_(std::move(settings)) {}

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  ServerState& state_;
  Engine& engine_;
  CompletionSettings settings_;
};

using ChatCompletionsHttpHandler =
    CompletionHttpHandler<openai::ChatCompletionRpc>;
using TextCompletionsHttpHandler =
    CompletionHttpHandler<openai::TextCompletionRpc>;

// ---------------------------------------------------------------------------
// Handle: parse → build request → start session → render events.

template <typename Rpc>
async_simple::coro::Lazy<void> CompletionHttpHandler<Rpc>::Handle(
    coro_http_request& request, coro_http_response& response) {
  constexpr bool kIsChat = std::is_same_v<Rpc, openai::ChatCompletionRpc>;

  // 1. Parse (plain JSON errors answer 400 before anything else).
  auto rpc = ParseRpc<Rpc>(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }

  // 2. Sampling params (protocol field assembly + validation).
  sampling::SamplingParams params;
  if (Status status = openai::BuildSamplingParams(
          *rpc, settings_.default_sampling, settings_.vocab.max_token_id,
          settings_.default_completion_max_tokens, &params);
      !status.ok()) {
    SetError(response, cin::status_type::bad_request, status);
    co_return;
  }

  // 3. Validate before admission so a malformed request always gets 400.
  ServerState::Guard guard(state_, /*gated=*/true);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  GenerationInput completion;
  if constexpr (kIsChat) {
    completion.messages_json = std::move(rpc->messages_json);
    completion.chat_options.add_generation_prompt = true;
    completion.chat_options.tools_json = std::move(rpc->tools_json);
  } else {
    completion.prompt = std::move(rpc->prompt);
  }
  completion.sampling = std::move(params);
  const std::string model =
      rpc->model.empty() ? settings_.served_model_name : rpc->model;

  TaskPoster poster = MakeTaskPoster(request.get_conn());
  CompletionStream stream = engine_.Generate(std::move(completion), poster);

  // Destroy the registration before the stream and its admission guard.
  // Closing the socket on its executor also unblocks a slow SSE write.
  auto writer = rpc->stream ? request.get_conn()->shared_from_this() : nullptr;
  std::stop_callback cancel(state_.cancellation(), [&stream, &poster, writer] {
    stream.Cancel();
    if (writer) poster.post([writer] { writer->close(); });
  });

  // 4. Consume: the session's events drive everything after here.
  RequestMeta meta;
  CompletionEvent terminal;        // Filled by the terminal event.
  std::string text;                // Buffered accumulation.
  bool headers_committed = false;  // Streaming only.
  bool dead = false;               // Streaming write failure.

  while (auto event = co_await stream.Next()) {
    // A failed write must not release the slot while the session still
    // needs the IO loop. Consume through the terminal without more writes.
    if (dead) continue;
    switch (event->kind) {
      case CompletionEvent::Kind::kStarted: {
        meta = RequestMeta{
            .id = absl::StrCat(kIsChat ? "chatcmpl-" : "cmpl-",
                               event->request_id),
            .model = model,
            .created = event->created,
        };
        if (rpc->stream) {
          auto* conn = request.get_conn();
          response.set_delay(true);
          response.set_status(cin::status_type::ok);
          // Chunked framing: without this the response head would carry
          // the default status body ("200 OK") plus a Content-Length,
          // and clients would discard the frames after it.
          response.set_format_type(cin::format_type::chunked);
          response.add_header("Content-Type", "text/event-stream");
          response.add_header("Cache-Control", "no-cache");
          response.add_header("X-Accel-Buffering", "no");
          headers_committed = co_await conn->begin_chunked();
          if (!headers_committed) {
            stream.Cancel();
            dead = true;
          }
        }
        break;
      }
      case CompletionEvent::Kind::kTextDelta: {
        if (!rpc->stream) {
          text.append(event->text_delta);
          break;
        }
        // Every SSE payload is a chunk JSON (OpenAI shape) — a raw text
        // frame would break any standards-compliant client's parser.
        std::string payload;
        if constexpr (kIsChat) {
          openai::ChatChunk chunk;
          chunk.id = meta.id;
          chunk.model = meta.model;
          chunk.created = meta.created;
          chunk.delta_content = event->text_delta;
          payload = openai::ToJson(chunk);
        } else {
          openai::CompletionChunk chunk;
          chunk.id = meta.id;
          chunk.model = meta.model;
          chunk.created = meta.created;
          chunk.delta_text = event->text_delta;
          payload = openai::ToJson(chunk);
        }
        if (!co_await request.get_conn()->write_chunked(
                SseFrame(std::move(payload)))) {
          stream.Cancel();  // Dead connection: stop generating.
          dead = true;
        }
        break;
      }
      case CompletionEvent::Kind::kTerminal:
        terminal = std::move(*event);
        break;
    }
  }
  if (dead) co_return;
  if (state_.cancellation().stop_requested()) {
    if (!rpc->stream) SetOverloaded(response);
    co_return;
  }

  // 5. Respond.
  if (rpc->stream) {
    if (!headers_committed) {
      // The first event was the terminal: a prologue failure, answered
      // with a clean HTTP status (no headers committed yet).
      RespondSessionFailure(response, terminal.failure, terminal.error);
      co_return;
    }
    if (terminal.failure != SessionFailurePhase::kNone) {
      co_await request.get_conn()->write_chunked(
          SseFrame(openai::ErrorBody(terminal.error.message(),
                                     "server_error", "")));
    } else {
      const bool include_usage = rpc->stream_options.include_usage;
      if constexpr (kIsChat) {
        co_await WriteFinishFrames(openai::ChatChunk{}, meta, terminal,
                                   include_usage, request.get_conn());
      } else {
        co_await WriteFinishFrames(openai::CompletionChunk{}, meta, terminal,
                                   include_usage, request.get_conn());
      }
    }
    co_await request.get_conn()->write_chunked(SseFrame("[DONE]"));
    co_await request.get_conn()->end_chunked();
    co_return;
  }

  // Buffered.
  if (terminal.failure != SessionFailurePhase::kNone) {
    RespondSessionFailure(response, terminal.failure, terminal.error);
    co_return;
  }
  CompletionResult result;
  result.reason = terminal.reason;
  result.text = std::move(text);
  result.prompt_tokens = terminal.prompt_tokens;
  result.completion_tokens = terminal.completion_tokens;
  SetJson(response, cin::status_type::ok,
          kIsChat ? openai::FormatChatResponse(result, meta)
                  : openai::FormatCompletionResponse(result, meta));
  co_return;
}

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_COMPLETION_HANDLER_H_
