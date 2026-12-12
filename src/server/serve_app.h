#ifndef INFERX_SERVER_SERVE_APP_H_
#define INFERX_SERVER_SERVE_APP_H_

#include <memory>

#include "inferx/core/status.h"
#include "inferx/server/serve.h"

namespace inferx {

class Engine;
class EngineCore;
class TokenizerService;

}  // namespace inferx

namespace inferx::server {

/// \brief The serving application: the assembly root and lifecycle
///        owner.
///
/// Create builds the engine, endpoint handlers, routes and HTTP frontend
/// and wires the engine failure hook to the frontend drain. Run()
/// serves until a shutdown signal drains the frontend, then stops the
/// engine; destruction unwinds the components in reverse order.
///
/// RunServe is a thin wrapper over this class. The public header is
/// pimpl-clean: no framework or component types leak out.
class ServeApp {
 public:
  /// \brief Builds the app from a resolved configuration (validated
  ///        here): engine, handlers, routes and frontend.
  static StatusOr<std::unique_ptr<ServeApp>> Create(
      const ServeConfig& config);

  /// Without a backend only tokenizer and system routes are registered.
  static StatusOr<std::unique_ptr<ServeApp>> CreateForTest(
      const ServeConfig& config, std::shared_ptr<TokenizerService> tokenizer,
      std::unique_ptr<EngineCore> backend = nullptr);

  ~ServeApp();

  ServeApp(const ServeApp&) = delete;
  ServeApp& operator=(const ServeApp&) = delete;

  /// \brief Serves until shutdown: frontend Run() blocks through the
  ///        graceful drain, then the engine is stopped and joined.
  ///        Returns the first configuration or fatal error.
  [[nodiscard]] Status Run();

  /// \brief Thread-safe, idempotent external shutdown trigger (the
  ///        engine failure hook and admin endpoints land here).
  void Shutdown();

 private:
  ServeApp(const ServeConfig& config, std::shared_ptr<TokenizerService> tokenizer,
           std::unique_ptr<Engine> engine);

  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_SERVE_APP_H_
