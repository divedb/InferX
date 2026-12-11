#ifndef INFERX_SERVER_HTTP_HTTP_HANDLER_H_
#define INFERX_SERVER_HTTP_HTTP_HANDLER_H_

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief One endpoint of the HTTP API (docs/server_design.md §12.2).
///
/// Handle IS one request's session coroutine: per-request state
/// (sampling params, decode buffers, byte counters) lives in the
/// coroutine frame, which suspends at each async boundary and resumes
/// on the handler's IO loop. Responses are filled in place; streaming
/// completions write SSE frames directly through the connection's
/// chunked writer.
///
/// Handlers keep coro_http native types (decision B): the framework
/// boundary is the directory layout, not an abstraction layer.
/// Construction is narrow — each endpoint class takes exactly the
/// collaborators it needs; the route table lives in routes.cc and the
/// Router owns the instances.
class HttpHandler {
 public:
  virtual ~HttpHandler() = default;

  /// \brief Runs one request to completion (response fully written or
  ///        the connection failed).
  virtual async_simple::coro::Lazy<void> Handle(coro_http_request& request,
                                                coro_http_response& response) = 0;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_HTTP_HANDLER_H_
