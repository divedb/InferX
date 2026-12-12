#ifndef INFERX_SERVER_HTTP_DETOKENIZE_HANDLER_H_
#define INFERX_SERVER_HTTP_DETOKENIZE_HANDLER_H_

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"
#include "server/server_state.h"

namespace inferx {

class TokenizerService;

}  // namespace inferx

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief POST /v1/detokenize — synchronous, on the calling thread's
///        decode tokenizer (decode is fast and needs no queueing).
class DetokenizeHttpHandler : public HttpHandler {
 public:
  /// Decode on the calling thread while holding an ungated drain slot.
  DetokenizeHttpHandler(TokenizerService& tokenizer, ServerState& state);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  TokenizerService& tokenizer_;
  ServerState& state_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_DETOKENIZE_HANDLER_H_
