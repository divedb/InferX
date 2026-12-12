#ifndef INFERX_SERVER_HTTP_TOKENIZE_HANDLER_H_
#define INFERX_SERVER_HTTP_TOKENIZE_HANDLER_H_

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"

namespace inferx {

class TokenizerPool;

}  // namespace inferx

namespace inferx::server {

class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief POST /v1/tokenize — the encode path without the engine
///        (ungated inflight slot: tracked for draining, not
///        admission-limited).
class TokenizeHttpHandler : public HttpHandler {
 public:
  /// \param tokenizers Prompt-encode pool (must be non-null).
  /// \param state      Drain coordination (must be non-null).
  TokenizeHttpHandler(TokenizerPool* tokenizers, ServerState* state);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  TokenizerPool* tokenizers_;
  ServerState* state_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_TOKENIZE_HANDLER_H_
