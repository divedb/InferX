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
///   server.Run();       // blocks until shutdown drains and quits
///   server.Shutdown();  // external drain trigger
/// \endcode
///
/// The constructor wires transport configuration and registers the
/// Router's route table (bearer auth on entries that ask for it).
/// Run() installs the SIGTERM/SIGINT handlers (both trigger a graceful
/// drain) and blocks in the coro_http server's accept loop.
/// Shutdown() is the external drain trigger (engine failure hook,
/// admin endpoint).
///
/// Implementation detail is fully hidden (pimpl): this header — and
/// anything that includes it — sees no coro_http/asio types.
class HttpServer {
 public:
  /// \brief Wires the frontend: transport configuration plus route
  ///        registration.
  ///
  /// \param config Transport, auth, limits, and timeouts; validated by
  ///               the CLI/config layer (and ServerStack::Create)
  ///               before construction — asserted here in checked
  ///               builds, not re-validated at runtime.
  /// \param router The route table to mount; moved in — its handlers
  ///               live with the frontend afterwards.
  /// \param state  Shared serving state (drain phase, in-flight
  ///               accounting); referenced, must outlive the server —
  ///               admission and drain coordination run through it.
  HttpServer(ServerConfig config, Router router, ServerState& state);

  ~HttpServer();

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  /// \brief Installs the signal handlers and serves until shutdown.
  ///
  /// Blocks in the coro_http accept loop until a graceful drain
  /// finishes, triggered by SIGINT/SIGTERM, Shutdown(), or the engine
  /// failure hook. The configuration is assumed valid (validated by
  /// the CLI/config layer before construction; see the constructor).
  ///
  /// \return OK after a complete drain, or the transport error from
  ///         the accept loop.
  [[nodiscard]] Status Run();

  /// \brief Requests a graceful shutdown of the frontend.
  ///
  /// Rejects new work, waits (up to drain_timeout) for in-flight
  /// requests, then quits the accept loop so Run() returns. Safe from
  /// any thread; idempotent.
  ///
  /// \return None — the drain runs on its own thread; Run() returns
  ///         once the server has stopped.
  void Shutdown();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_HTTP_SERVER_H_
