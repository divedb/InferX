#ifndef INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_
#define INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_

#include <string>
#include <utility>

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"
#include "inferx/engine/engine.h"
#include "server/server_state.h"

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief POST /v1/embeddings — an HTTP adapter over
///        Engine::Embed: parse the RPC, admit the session, render
///        its single terminal event (docs/server_design.md §5.5).
///        Registered only when an inference service exists.
class EmbeddingHttpHandler : public HttpHandler {
 public:
  /// \param state          HTTP admission and drain accounting.
  /// \param engine         Runs the embedding session.
  /// \param served_model_name Reported when the request omits `model`.
  EmbeddingHttpHandler(ServerState& state, Engine& engine,
                       std::string served_model_name);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  ServerState& state_;
  Engine& engine_;
  std::string served_model_name_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_EMBEDDING_HANDLER_H_
