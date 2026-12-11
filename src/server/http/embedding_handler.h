#ifndef INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_
#define INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_

#include <string>

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"

namespace inferx::server {

class TokenizerPool;
class EngineCore;
class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief POST /v1/embeddings — encode, submit, one terminal carrying
///        the vector. Engine integration pending: a null engine
///        answers 404 (the endpoint is advertised only once a model
///        with a pooling head serves it).
class EmbeddingHttpHandler : public HttpHandler {
 public:
  /// \param tokenizers        Prompt-encode pool (must be non-null).
  /// \param engine            Inference engine; null → 404.
  /// \param state             Admission + drain (must be non-null).
  /// \param served_model_name Reported when the request omits `model`.
  EmbeddingHttpHandler(TokenizerPool* tokenizers, EngineCore* engine,
                       ServerState* state, std::string served_model_name);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  TokenizerPool* tokenizers_;
  EngineCore* engine_;
  ServerState* state_;
  std::string served_model_name_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_
