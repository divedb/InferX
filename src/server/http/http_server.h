#ifndef INFERX_SERVER_HTTP_HTTP_SERVER_H_
#define INFERX_SERVER_HTTP_HTTP_SERVER_H_

#include <memory>
#include <utility>

#include "inferx/config/server_config.h"
#include "inferx/core/status.h"

namespace inferx::server {

class ServerState;

namespace http {

class Router;

}  // namespace inferx::server::http
}  // namespace inferx::server

namespace inferx::server::http {

/// \brief The OpenAI-compatible HTTP frontend (coro_http /
///        yalantinglibs underneath): transport only.
///
/// Usage:
/// \code
///   HttpServer server(std::move(server_config), std::move(router), state);
///   server.Run();   // blocks until shutdown drains and quits
/// \endcode
///
/// The constructor wires transport configuration and mounts the
/// Router's route table (bearer auth on entries that ask for it).
/// Run() installs the SIGTERM/SIGINT handlers (both trigger a graceful
/// drain) and blocks in the coro_http server's accept loop.
/// RequestShutdown() is the external drain trigger (engine failure
/// hook, admin endpoint).
///
/// Implementation detail is fully hidden (pimpl): this header — and
/// anything that includes it — sees no coro_http/asio types.
class HttpServer {
 public:
  /// \brief Wires the frontend.
  ///
  /// \param config Transport, auth, limits, and timeouts.
  /// \param router The route table to mount (moved in).
  /// \param state  Shared serving state (drain phase, in-flight
  ///               accounting); must outlive the server — admission
  ///               and drain coordination run through it.
  HttpServer(ServerConfig config, Router router, ServerState& state);

  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  /// \brief Installs signal handlers and serves until shutdown. Returns
  ///        the construction/validation error without starting if the
  ///        configuration was rejected.
  [[nodiscard]] Status Run();

  /// \brief Thread-safe, idempotent. Rejects new work, waits (up to
  ///        drain_timeout) for in-flight requests, then quits the loop.
  void RequestShutdown();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_HTTP_SERVER_H_
