#ifndef INFERX_SERVER_HTTP_ROUTER_H_
#define INFERX_SERVER_HTTP_ROUTER_H_

#include <functional>
#include <string>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief The invoke target of one route: one handler-coroutine entry
///        point over the framework-native request/response types (the
///        same signature coro_http stores internally).
using HandlerFn = std::function<async_simple::coro::Lazy<void>(
    coro_http_request&, coro_http_response&)>;

/// \brief The route table, decoupled from transport configuration
///        (docs/server_design.md §12.2). HttpServer mounts every entry
///        on its coro_http server; entries carrying require_auth get
///        the bearer auth aspect attached at mount time.
///
/// v1 (Step 1): plain function entries over the existing Handlers
/// methods. v2 (Step 2) will own HttpHandler instances instead —
/// HttpServer's mounting code is identical across both.
class Router {
 public:
  struct Entry {
    cinatra::http_method method;
    std::string path;
    /// Bearer auth guards the route (an empty key list disables auth
    /// at mount time).
    bool require_auth = true;
    HandlerFn invoke;
  };

  /// \brief Appends one route; entries mount in insertion order.
  void Add(cinatra::http_method method, std::string path,
           bool require_auth, HandlerFn invoke);

  const std::vector<Entry>& entries() const { return entries_; }

 private:
  std::vector<Entry> entries_;
};

inline void Router::Add(cinatra::http_method method, std::string path,
                        bool require_auth, HandlerFn invoke) {
  entries_.push_back(
      Entry{method, std::move(path), require_auth, std::move(invoke)});
}

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_ROUTER_H_
