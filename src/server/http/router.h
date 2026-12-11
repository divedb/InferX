#ifndef INFERX_SERVER_HTTP_ROUTER_H_
#define INFERX_SERVER_HTTP_ROUTER_H_

#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief The invoke target of one route: one handler-coroutine entry
///        point over the framework-native request/response types (the
///        same signature coro_http stores internally).
using HandlerFn = std::function<async_simple::coro::Lazy<void>(
    coro_http_request&, coro_http_response&)>;

/// \brief The route table plus the handler registry, decoupled from
///        transport configuration (docs/server_design.md §12.2).
///        HttpServer mounts every entry on its coro_http server;
///        entries carrying require_auth get the bearer auth aspect
///        attached at mount time.
///
/// The Router owns its handlers (they live as long as the frontend).
/// Registration is explicit — routes.cc is the one place that knows
/// the endpoint set, and the composition root never sees individual
/// handler classes.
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

  /// \brief Takes ownership of \p handler and appends one route;
  ///        entries mount in insertion order.
  void Add(cinatra::http_method method, std::string path,
           bool require_auth, std::unique_ptr<HttpHandler> handler);

  const std::vector<Entry>& entries() const { return entries_; }

  Router() = default;
  Router(Router&&) = default;
  Router& operator=(Router&&) = default;
  Router(const Router&) = delete;
  Router& operator=(const Router&) = delete;

 private:
  /// Handler ownership; entries_ invoke through stable raw pointers.
  std::vector<std::unique_ptr<HttpHandler>> handlers_;
  std::vector<Entry> entries_;
};

inline void Router::Add(cinatra::http_method method, std::string path,
                        bool require_auth,
                        std::unique_ptr<HttpHandler> handler) {
  HttpHandler* raw = handler.get();
  HandlerFn invoke = [raw](coro_http_request& req,
                           coro_http_response& resp)
                          -> async_simple::coro::Lazy<void> {
    co_return co_await raw->Handle(req, resp);
  };
  handlers_.push_back(std::move(handler));
  entries_.push_back(
      Entry{method, std::move(path), require_auth, std::move(invoke)});
}

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_ROUTER_H_
