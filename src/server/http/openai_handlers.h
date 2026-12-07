#ifndef INFERX_SERVER_HTTP_OPENAI_HANDLERS_H_
#define INFERX_SERVER_HTTP_OPENAI_HANDLERS_H_

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "drogon/HttpController.h"
#include "drogon/HttpRequest.h"
#include "drogon/HttpResponse.h"
#include "inferx/sampling/sampling_params.h"
#include "server/request_session.h"
#include "server/tokenizer_pool.h"

namespace inferx::server::http {

class SseSink;

/// \brief Common chunk metadata shared by every SSE frame of one request.
struct ChunkMeta {
  std::string id;
  std::string model;
  std::int64_t created = 0;
};

/// \brief Endpoint-specific inputs to the shared inference flow
///        (docs/server_design.md §5.7). The handler parses and validates
///        its request, fills this struct, and co_awaits
///        RunInferenceFlow; everything from admission to the terminal
///        response is common.
struct InferenceFlow {
  SessionKind kind = SessionKind::kChat;
  bool stream = false;
  std::vector<std::string> stop_strings;
  sampling::SamplingParams params;
  TokenizeJob job;  ///< Prompt payload (chat template or raw text).

  /// \brief SSE sink for streaming requests (endpoint framing); null for
  ///        non-streaming. Called once, before tokenization.
  std::function<std::shared_ptr<SseSink>(const ChunkMeta&)> make_sink;

  /// \brief Success body for non-streaming requests. Errors are mapped
  ///        uniformly by the shared flow.
  std::function<drogon::HttpResponsePtr(const ChunkMeta&,
                                        const SessionTerminal&)>
      make_response;
};

/// \brief The shared admission → tokenization → submission → await flow
///        for both inference endpoints. Suspension points: tokenization
///        and the session terminal.
drogon::Task<> RunInferenceFlow(
    drogon::HttpRequestPtr request,
    std::function<void(const drogon::HttpResponsePtr&)> callback,
    InferenceFlow flow);

/// \brief POST /v1/chat/completions — OpenAI chat endpoint, streaming
///        and non-streaming.
class ChatCompletionsController
    : public drogon::HttpController<ChatCompletionsController, false> {
 public:
  METHOD_LIST_BEGIN
  ADD_METHOD_TO(ChatCompletionsController::Handle, "/v1/chat/completions",
                drogon::Post, "inferx::server::http::BearerAuthFilter");
  METHOD_LIST_END

  drogon::Task<> Handle(
      drogon::HttpRequestPtr request,
      std::function<void(const drogon::HttpResponsePtr&)> callback);
};

/// \brief POST /v1/completions — OpenAI text-completion endpoint.
class CompletionsController
    : public drogon::HttpController<CompletionsController, false> {
 public:
  METHOD_LIST_BEGIN
  ADD_METHOD_TO(CompletionsController::Handle, "/v1/completions",
                drogon::Post, "inferx::server::http::BearerAuthFilter");
  METHOD_LIST_END

  drogon::Task<> Handle(
      drogon::HttpRequestPtr request,
      std::function<void(const drogon::HttpResponsePtr&)> callback);
};

/// \brief GET /v1/models — the single served model.
class ModelsController : public drogon::HttpController<ModelsController, false> {
 public:
  METHOD_LIST_BEGIN
  ADD_METHOD_TO(ModelsController::Handle, "/v1/models", drogon::Get,
                "inferx::server::http::BearerAuthFilter");
  METHOD_LIST_END

  void Handle(const drogon::HttpRequestPtr& request,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback);
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_OPENAI_HANDLERS_H_
