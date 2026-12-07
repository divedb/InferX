#ifndef INFERX_SERVER_HTTP_HTTP_SERVER_H_
#define INFERX_SERVER_HTTP_HTTP_SERVER_H_

#include "inferx/core/status.h"

namespace inferx::server {

class ServerContext;

namespace http {

/// \brief Configures and runs the Drogon application
///        (docs/server_design.md §5.7, §8). Owns nothing; borrows the
///        ServerContext for the process lifetime.
class HttpServer {
 public:
  /// \brief Applies ServerConfig to drogon::app() (§4.8 mapping),
  ///        registers the auth filter, controllers, connection callback,
  ///        and signal handlers. Idempotent; called before Run().
  static Status Configure(ServerContext& context);

  /// \brief Blocks in drogon::app().run() until quit(); returns
  ///        afterwards. Signals drive BeginShutdown, which calls quit()
  ///        last.
  static void Run();

  /// \brief Begins the shutdown sequence (§8.2 diagram D6). Thread-safe;
  ///        idempotent. Called from signal handlers, the engine-failure
  ///        hook, and tests.
  static void BeginShutdown(ServerContext& context);
};

}  // namespace inferx::server::http
}  // namespace inferx::server

#endif  // INFERX_SERVER_HTTP_HTTP_SERVER_H_
