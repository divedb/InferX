#include "http/openai_handlers.h"

#include <chrono>
#include <ctime>
#include <memory>
#include <string>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "drogon/HttpAppFramework.h"
#include "inferx/engine/request_types.h"
#include "inferx/tokenizer/id.h"
#include "json/json.h"
#include "server/engine_core.h"
#include "server/openai_protocol.h"
#include "server/server_context.h"
#include "trantor/net/EventLoop.h"

#include "http/connection_registry.h"
#include "http/sse_sink.h"
#include "http/tokenize_awaiter.h"

namespace inferx::server::http {

namespace {

std::int64_t NowUnixSeconds() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

drogon::HttpResponsePtr JsonResponse(std::string body,
                                     drogon::HttpStatusCode code) {
  auto response = drogon::HttpResponse::newHttpResponse();
  response->setStatusCode(code);
  response->setContentTypeCode(drogon::CT_APPLICATION_JSON);
  response->setBody(std::move(body));
  return response;
}

/// \brief Error response with the OpenAI body derived from a Status.
drogon::HttpResponsePtr ErrorResponse(const Status& status,
                                      drogon::HttpStatusCode code) {
  return JsonResponse(openai::ErrorBody(status.message(),
                                        code == drogon::k400BadRequest
                                            ? "invalid_request_error"
                                            : "server_error",
                                        ""),
                      code);
}

/// \brief Status → HTTP code for statuses that surface at the edge.
drogon::HttpStatusCode HttpCodeFor(const Status& status) {
  if (absl::StartsWith(status.message(), "queue_timeout")) {
    return drogon::k503ServiceUnavailable;
  }
  if (absl::StartsWith(status.message(), "request_timeout") ||
      absl::StartsWith(status.message(), "stream_write_timeout")) {
    return drogon::k504GatewayTimeout;
  }
  switch (status.code()) {
    case absl::StatusCode::kInvalidArgument:
      return drogon::k400BadRequest;
    case absl::StatusCode::kResourceExhausted:
      return drogon::k429TooManyRequests;  // Engine admission line.
    case absl::StatusCode::kUnavailable:
    case absl::StatusCode::kCancelled:
      return drogon::k503ServiceUnavailable;
    case absl::StatusCode::kDeadlineExceeded:
      return drogon::k504GatewayTimeout;
    default:
      return drogon::k500InternalServerError;
  }
}

/// \brief Arms the §4.7 timers on the session's loop. Every callback is a
///        no-op after the session finished, so timers need no
///        cancellation; the write-stall watchdog self-chains while the
///        session lives.
void ArmTimeouts(trantor::EventLoop* loop,
                 const std::shared_ptr<RequestSession>& session,
                 const ServerConfig& config, bool streaming) {
  const auto weak = std::weak_ptr<RequestSession>(session);
  loop->runAfter(
      static_cast<double>(config.queue_wait_timeout.count()),
      [weak] {
        if (auto s = weak.lock();
            s != nullptr && !s->progressed() && !s->finished()) {
          s->Cancel(SessionCancelReason::kQueueTimeout);
        }
      });
  loop->runAfter(static_cast<double>(config.request_timeout.count()),
                 [weak] {
                   if (auto s = weak.lock(); s != nullptr && !s->finished()) {
                     s->Cancel(SessionCancelReason::kRequestTimeout);
                   }
                 });
  if (!streaming) return;
  // Write-stall watchdog: pending unchanged and nonzero across ticks.
  const double interval =
      static_cast<double>(config.stream_write_timeout.count());
  auto last_pending = std::make_shared<std::size_t>(
      std::numeric_limits<std::size_t>::max());
  auto chain = std::make_shared<std::function<void()>>();
  *chain = [loop, weak, last_pending, chain, interval] {
    auto session = weak.lock();
    if (session == nullptr || session->finished()) return;
    const std::size_t pending = session->pending_tokens();
    if (pending > 0 && pending == *last_pending) {
      session->Cancel(SessionCancelReason::kWriteStall);
      return;
    }
    *last_pending = pending;
    loop->runAfter(interval, *chain);
  };
  loop->runAfter(interval, *chain);
}

std::string FinishReasonString(FinishReason reason) {
  return reason == FinishReason::kLengthCapped ? "length" : "stop";
}

openai::Usage TerminalUsage(const SessionTerminal& terminal) {
  return openai::Usage{terminal.prompt_tokens, terminal.completion_tokens,
                       terminal.prompt_tokens +
                           terminal.completion_tokens};
}

openai::ChatChunk MakeChatChunk(const ChunkMeta& meta,
                                absl::string_view delta) {
  openai::ChatChunk chunk;
  chunk.id = meta.id;
  chunk.model = meta.model;
  chunk.created = meta.created;
  chunk.delta_content = std::string(delta);
  return chunk;
}

openai::CompletionChunk MakeCompletionChunk(const ChunkMeta& meta,
                                            absl::string_view delta) {
  openai::CompletionChunk chunk;
  chunk.id = meta.id;
  chunk.model = meta.model;
  chunk.created = meta.created;
  chunk.delta_text = std::string(delta);
  return chunk;
}

/// \brief Creates the streaming sink with chat-completion framing.
std::shared_ptr<SseSink> MakeChatSink(const ChunkMeta& meta,
                                      const openai::StreamOptions& options,
                                      bool early_headers) {
  return std::make_shared<SseSink>(
      [meta](absl::string_view delta) {
        return openai::ToJson(MakeChatChunk(meta, delta));
      },
      [meta](const SessionTerminal& terminal) {
        openai::ChatChunk chunk = MakeChatChunk(meta, "");
        chunk.finish_reason = FinishReasonString(terminal.reason);
        return openai::ToJson(chunk);
      },
      options.include_usage
          ? std::function<std::string(const SessionTerminal&)>(
                [meta](const SessionTerminal& terminal) {
                  openai::ChatChunk chunk = MakeChatChunk(meta, "");
                  chunk.usage = TerminalUsage(terminal);
                  return openai::ToJson(chunk);
                })
          : nullptr,
      [](const Status& status) {
        return openai::ErrorBody(status.message(), "server_error", "");
      },
      early_headers);
}

std::shared_ptr<SseSink> MakeCompletionSink(
    const ChunkMeta& meta, const openai::StreamOptions& options,
    bool early_headers) {
  return std::make_shared<SseSink>(
      [meta](absl::string_view delta) {
        return openai::ToJson(MakeCompletionChunk(meta, delta));
      },
      [meta](const SessionTerminal& terminal) {
        openai::CompletionChunk chunk = MakeCompletionChunk(meta, "");
        chunk.finish_reason = FinishReasonString(terminal.reason);
        return openai::ToJson(chunk);
      },
      options.include_usage
          ? std::function<std::string(const SessionTerminal&)>(
                [meta](const SessionTerminal& terminal) {
                  openai::CompletionChunk chunk = MakeCompletionChunk(meta, "");
                  chunk.usage = TerminalUsage(terminal);
                  return openai::ToJson(chunk);
                })
          : nullptr,
      [](const Status& status) {
        return openai::ErrorBody(status.message(), "server_error", "");
      },
      early_headers);
}

/// \brief Builds the stream response; headers flush when the flow calls
///        the callback, then Drogon invokes `on_stream` on this loop with
///        the live stream, which the sink takes over.
drogon::HttpResponsePtr MakeStreamResponse(
    const std::shared_ptr<SseSink>& sink) {
  auto response = drogon::HttpResponse::newAsyncStreamResponse(
      [sink](drogon::ResponseStreamPtr stream) {
        sink->Attach(std::move(stream));
      },
      /*disableKickoffTimeout=*/true);  // Our own stream_write_timeout
                                        // replaces trantor's idle kick.
  response->setStatusCode(drogon::k200OK);
  response->setContentTypeString("text/event-stream");
  response->addHeader("Cache-Control", "no-cache");
  response->addHeader("X-Accel-Buffering", "no");
  return response;
}

/// \brief Admission common to both inference endpoints. On failure the
///        callback has already been answered.
bool AdmitOrRespond(const drogon::HttpRequestPtr& request,
                    const std::function<void(const drogon::HttpResponsePtr&)>&
                        callback) {
  auto* ctx = ServerContext::Instance();
  if (ctx == nullptr) {
    callback(ErrorResponse(InternalError("server not initialized"),
                           drogon::k500InternalServerError));
    return false;
  }
  if (ctx->shutdown.load(std::memory_order_relaxed) !=
      ShutdownPhase::kRunning) {
    callback(
        JsonResponse(openai::ErrorBody("server is draining",
                                       "server_error", ""),
                     drogon::k503ServiceUnavailable));
    return false;
  }
  if (request->getMethod() != drogon::Post) {
    callback(ErrorResponse(InvalidArgumentError("method not allowed"),
                           drogon::k405MethodNotAllowed));
    return false;
  }
  if (ctx->inflight.fetch_add(1) >= ctx->config.max_inflight_requests) {
    ctx->inflight.fetch_sub(1);
    auto response = JsonResponse(
        openai::ErrorBody("server overloaded", "server_error", ""),
        drogon::k503ServiceUnavailable);
    response->addHeader("Retry-After", "1");
    callback(response);
    return false;
  }
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Shared inference flow

drogon::Task<> RunInferenceFlow(
    drogon::HttpRequestPtr request,
    std::function<void(const drogon::HttpResponsePtr&)> callback,
    InferenceFlow flow) {
  auto* ctx = ServerContext::Instance();
  if (!AdmitOrRespond(request, callback)) co_return;
  auto inflight_guard = absl::MakeCleanup(
      [ctx] { ctx->inflight.fetch_sub(1); });  // Single decrement point.

  auto* loop = trantor::EventLoop::getEventLoopOfCurrentThread();
  const std::size_t io_index = drogon::app().getCurrentThreadIndex();
  const ServerConfig& server_config = ctx->config;
  const auto& decode_tokenizer = ctx->tokenizers->DecodeTokenizer(io_index);

  // (1) Session + disconnect registration.
  const RequestId id = ctx->engine->AllocateId();
  ChunkMeta meta{.id = absl::StrCat(
                     flow.kind == SessionKind::kChat ? "chatcmpl-" : "cmpl-",
                     id),
                 .model = ctx->served_model_name,  // Handler may override.
                 .created = NowUnixSeconds()};
  auto session = RequestSession::Create(
      flow.kind, flow.stream, id, std::move(flow.stop_strings),
      server_config.max_pending_tokens, server_config.max_output_bytes,
      server_config.max_write_batch_bytes, decode_tokenizer);
  session->SetDispatcher([loop, weak = session->weak_from_this()] {
    loop->queueInLoop([weak] {
      if (auto locked = weak.lock()) locked->Drain();
    });
  });
  RegisterSessionWithConnection(request, session);
  std::shared_ptr<SseSink> sink;
  if (flow.stream && flow.make_sink != nullptr) {
    sink = flow.make_sink(meta);
    session->SetSink(sink);
  }

  // (2) Tokenization — suspension point 1; worker resumes on this loop.
  auto prompt =
      co_await TokenizeAwaiter(ctx->tokenizers, loop, std::move(flow.job));
  if (!prompt.ok()) {
    callback(ErrorResponse(
        prompt.status(),
        prompt.status().code() == absl::StatusCode::kResourceExhausted
            ? drogon::k503ServiceUnavailable
            : drogon::k400BadRequest));
    co_return;
  }
  if (session->finished()) co_return;  // Client left during encode.

  // (3) Context-length check, then engine submission.
  if (static_cast<std::int64_t>(prompt->size()) + flow.params.max_tokens >
      ctx->model_max_len) {
    callback(ErrorResponse(
        InvalidArgumentError("prompt tokens (", prompt->size(),
                             ") plus max_tokens (", flow.params.max_tokens,
                             ") exceed the model context (",
                             ctx->model_max_len, ")"),
        drogon::k400BadRequest));
    co_return;
  }
  session->SetAbortHook(
      [ctx](RequestId request_id) { ctx->engine->Abort(request_id); });
  ctx->engine->Submit(EngineSubmission{
      Request(session->id(), std::move(*prompt), std::move(flow.params),
              RequestSession::MonotonicSeconds()),
      session});
  ArmTimeouts(loop, session, server_config, flow.stream);

  // (4) Initial response.
  if (flow.stream && sink != nullptr) {
    callback(MakeStreamResponse(sink));
    // Errors past this point travel as SSE error events (§4.5).
  }

  // (5) Terminal — suspension point 2; Drain already delivered every SSE
  //     frame before resuming us.
  SessionTerminal terminal = co_await session->AwaitFinish();
  if (!flow.stream) {
    if (terminal.error.ok()) {
      callback(flow.make_response(meta, terminal));
    } else {
      callback(ErrorResponse(terminal.error, HttpCodeFor(terminal.error)));
    }
  }
  co_return;  // inflight_guard decrements here.
}

// ---------------------------------------------------------------------------
// /v1/chat/completions

drogon::Task<> ChatCompletionsController::Handle(
    drogon::HttpRequestPtr request,
    std::function<void(const drogon::HttpResponsePtr&)> callback) {
  // Endpoint-specific parsing, sampling assembly, prompt preparation,
  // SSE framing, and response construction.
  auto rpc = openai::ParseChatCompletion(request->getBody());
  if (!rpc.ok()) {
    callback(ErrorResponse(rpc.status(), drogon::k400BadRequest));
    co_return;
  }
  auto* ctx = ServerContext::Instance();
  const auto& decode_tokenizer =
      ctx->tokenizers->DecodeTokenizer(drogon::app().getCurrentThreadIndex());
  InferenceFlow flow;
  flow.kind = SessionKind::kChat;
  flow.stream = rpc->stream;
  flow.stop_strings = rpc->stop_strings;
  if (Status status = openai::BuildSamplingParams(
          *rpc, ctx->default_sampling, *decode_tokenizer,
          ctx->config.default_completion_max_tokens, &flow.params);
      !status.ok()) {
    callback(ErrorResponse(status, drogon::k400BadRequest));
    co_return;
  }
  flow.job.messages_json = rpc->messages_json;
  flow.job.chat_options.add_generation_prompt = true;
  flow.job.chat_options.tools_json = rpc->tools_json;
  const bool early_headers = ctx->config.sse_early_headers;
  const std::string model =
      rpc->model.empty() ? ctx->served_model_name : rpc->model;
  flow.make_sink = [options = rpc->stream_options, early_headers, model](
                       const ChunkMeta& meta) {
    ChunkMeta framed = meta;
    framed.model = model;
    return MakeChatSink(framed, options, early_headers);
  };
  flow.make_response = [model](const ChunkMeta& meta,
                               const SessionTerminal& terminal) {
    openai::ChatCompletionResponse response;
    response.id = meta.id;
    response.model = model;
    response.created = meta.created;
    response.content = terminal.text;
    response.finish_reason = FinishReasonString(terminal.reason);
    response.usage = TerminalUsage(terminal);
    return JsonResponse(openai::ToJson(response), drogon::k200OK);
  };
  co_await RunInferenceFlow(std::move(request), std::move(callback),
                            std::move(flow));
}

// ---------------------------------------------------------------------------
// /v1/completions

drogon::Task<> CompletionsController::Handle(
    drogon::HttpRequestPtr request,
    std::function<void(const drogon::HttpResponsePtr&)> callback) {
  auto rpc = openai::ParseCompletion(request->getBody());
  if (!rpc.ok()) {
    callback(ErrorResponse(rpc.status(), drogon::k400BadRequest));
    co_return;
  }
  auto* ctx = ServerContext::Instance();
  const auto& decode_tokenizer =
      ctx->tokenizers->DecodeTokenizer(drogon::app().getCurrentThreadIndex());
  InferenceFlow flow;
  flow.kind = SessionKind::kCompletion;
  flow.stream = rpc->stream;
  flow.stop_strings = rpc->stop_strings;
  if (Status status = openai::BuildSamplingParams(
          *rpc, ctx->default_sampling, *decode_tokenizer,
          ctx->config.default_completion_max_tokens, &flow.params);
      !status.ok()) {
    callback(ErrorResponse(status, drogon::k400BadRequest));
    co_return;
  }
  flow.job.text = rpc->prompt;
  flow.job.encode_options.add_special_tokens = true;
  const bool early_headers = ctx->config.sse_early_headers;
  const std::string model =
      rpc->model.empty() ? ctx->served_model_name : rpc->model;
  flow.make_sink = [options = rpc->stream_options, early_headers, model](
                       const ChunkMeta& meta) {
    ChunkMeta framed = meta;
    framed.model = model;
    return MakeCompletionSink(framed, options, early_headers);
  };
  flow.make_response = [model](const ChunkMeta& meta,
                               const SessionTerminal& terminal) {
    openai::CompletionResponse response;
    response.id = meta.id;
    response.model = model;
    response.created = meta.created;
    response.text = terminal.text;
    response.finish_reason = FinishReasonString(terminal.reason);
    response.usage = TerminalUsage(terminal);
    return JsonResponse(openai::ToJson(response), drogon::k200OK);
  };
  co_await RunInferenceFlow(std::move(request), std::move(callback),
                            std::move(flow));
}

// ---------------------------------------------------------------------------
// /v1/models

void ModelsController::Handle(
    const drogon::HttpRequestPtr&,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
  auto* ctx = ServerContext::Instance();
  callback(JsonResponse(openai::ModelsJson(ctx->served_model_name,
                                           NowUnixSeconds()),
                        drogon::k200OK));
}

}  // namespace inferx::server::http
