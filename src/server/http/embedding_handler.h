#ifndef INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_
#define INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_

#include <string>

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"

namespace inferx {

class InferenceService;

}  // namespace inferx

namespace inferx::server {

class TokenizerPool;
class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief POST /v1/embeddings — encode, submit, one terminal carrying
///        the vector. Registered only when an inference service exists
///        (BuildRoutes, decision F); pooling-head detection refines
///        that gate once the engine lands.
class EmbeddingHttpHandler : public HttpHandler {
 public:
  /// \param tokenizers        Prompt-encode pool (must be non-null).
  /// \param engine            Inference service (non-null when the
  ///                          route is registered).
  /// \param state             Admission + drain (must be non-null).
  /// \param served_model_name Reported when the request omits `model`.
  EmbeddingHttpHandler(TokenizerPool* tokenizers,
                       InferenceService* engine, ServerState* state,
                       std::string served_model_name);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  TokenizerPool* tokenizers_;
  InferenceService* engine_;
  ServerState* state_;
  std::string served_model_name_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_
