#ifndef INFERX_SERVER_HTTP_TOKENIZE_HANDLER_H_
#define INFERX_SERVER_HTTP_TOKENIZE_HANDLER_H_

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"

namespace inferx {

class TokenizerService;

}  // namespace inferx

namespace inferx::server {

class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief POST /v1/tokenize — encode without inference
///        (ungated inflight slot: tracked for draining, not
///        admission-limited).
class TokenizeHttpHandler : public HttpHandler {
 public:
  /// \param tokenizer Provides prompt encoding (must be non-null).
  /// \param state      Drain coordination (must be non-null).
  TokenizeHttpHandler(TokenizerService& tokenizer, ServerState& state);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  TokenizerService& tokenizer_;
  ServerState& state_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_TOKENIZE_HANDLER_H_
