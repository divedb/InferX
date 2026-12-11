#ifndef INFERX_SERVER_HTTP_HANDLERS_H_
#define INFERX_SERVER_HTTP_HANDLERS_H_

#include <string>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "inferx/config/server_config.h"
#include "inferx/sampling/sampling_params.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "server/serving_types.h"

namespace cinatra {
class coro_http_request;
class coro_http_response;
}  // namespace cinatra

namespace inferx::server {

class TokenizerPool;
class EngineCore;
class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief The endpoint bodies. Each coroutine IS one request's session:
/// per-request state (sampling params, decode buffers, byte counters)
/// lives in the coroutine frame, suspended while waiting on the encoder
/// pool or the engine stream, resumed on the handler's IO loop.
///
/// Responses are filled in place (no response callback); streaming
/// completions write SSE frames directly through the connection's
/// chunked writer — every write is awaited, so a slow client naturally
/// suspends the handler and a dead one fails the write.
///
/// Threading: all methods run on coro_http IO threads. Cross-request
/// state (admission, drain phase) lives in ServerState, not here.
///
/// NOTE: this god-class is scheduled for decomposition into
/// per-endpoint HttpHandler classes (docs/server_design.md §13,
/// Step 2); its construction moved to the composition root in Step 1.
class Handlers {
 public:
  /// \param state Shared serving state (drain phase, in-flight
  ///               accounting); must outlive the handlers.
  Handlers(ServerConfig config, TokenizerPool* tokenizers,
           EngineCore* engine, std::string served_model_name,
           sampling::SamplingParams default_sampling, ServerState& state);

  Handlers(const Handlers&) = delete;
  Handlers& operator=(const Handlers&) = delete;

  // ---- POST /v1/... -----------------------------------------------------

  /// POST /v1/chat/completions
  async_simple::coro::Lazy<void> Chat(coro_http_request& request,
                                      coro_http_response& response);

  /// POST /v1/completions
  async_simple::coro::Lazy<void> Text(coro_http_request& request,
                                      coro_http_response& response);

  /// POST /v1/tokenize
  async_simple::coro::Lazy<void> Tokenize(coro_http_request& request,
                                          coro_http_response& response);

  /// POST /v1/detokenize
  async_simple::coro::Lazy<void> Detokenize(coro_http_request& request,
                                            coro_http_response& response);

  /// POST /v1/embeddings
  async_simple::coro::Lazy<void> Embedding(coro_http_request& request,
                                           coro_http_response& response);

  // ---- GET ---------------------------------------------------------------

  /// GET /v1/models
  void Models(coro_http_request& request, coro_http_response& response);

  /// GET /health — 200 while running, 503 while draining.
  void Health(coro_http_request& request, coro_http_response& response);

  /// GET /metrics
  void Metrics(coro_http_request& request, coro_http_response& response);

 private:
  /// Shared body of Chat and Text: parse → admit → encode → submit →
  /// consume stream. Rpc is openai::ChatCompletionRpc or
  /// openai::TextCompletionRpc.
  template <typename Rpc>
  async_simple::coro::Lazy<void> RunCompletion(coro_http_request& request,
                                               coro_http_response& response);

  /// \brief Decodes a token batch with the calling thread's decode
  ///        tokenizer (skip_special_tokens = true). Returns "" on
  ///        tokenizer failure (logged).
  std::string DecodeTokens(const std::vector<TokenId>& tokens);

  ServerConfig config_;
  TokenizerPool* tokenizers_;
  EngineCore* engine_;
  std::string served_model_name_;
  sampling::SamplingParams default_sampling_;
  VocabInfo vocab_;
  ServerState& state_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_HANDLERS_H_
