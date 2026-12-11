#ifndef INFERX_SERVER_SERVER_STACK_H_
#define INFERX_SERVER_SERVER_STACK_H_

#include <memory>

#include "inferx/core/status.h"
#include "inferx/server/serve.h"

namespace inferx {

class EngineCore;

}  // namespace inferx

namespace inferx::server {

class TokenizerPool;

/// \brief The serving application: the assembly root and lifecycle
///        owner (docs/server_design.md §12.2).
///
/// Create builds the stack in construction order — tokenizer pool,
/// engine core, endpoint handlers with the route table, HTTP frontend —
/// and wires the engine failure hook to the frontend drain. Run()
/// serves until a shutdown signal drains the frontend, then stops the
/// engine; destruction unwinds the components in reverse order.
///
/// RunServe is a thin wrapper over this class. The public header is
/// pimpl-clean: no framework or component types leak out.
class ServerStack {
 public:
  /// \brief Builds the stack from a resolved configuration (validated
  ///        here): real tokenizer pool, real engine once
  ///        EngineCore::Create lands, handlers, routes, frontend.
  static StatusOr<std::unique_ptr<ServerStack>> Create(
      const ServeConfig& config);

  /// \brief Test seam: assembles a stack over pre-built components.
  ///        \p engine may be null (completion/embedding routes are
  ///        then not registered). Does not validate the config.
  static StatusOr<std::unique_ptr<ServerStack>> CreateForTest(
      const ServeConfig& config, std::unique_ptr<TokenizerPool> tokenizers,
      std::unique_ptr<EngineCore> engine);

  ~ServerStack();

  ServerStack(const ServerStack&) = delete;
  ServerStack& operator=(const ServerStack&) = delete;

  /// \brief Serves until shutdown: frontend Run() blocks through the
  ///        graceful drain, then the engine is stopped and joined.
  ///        Returns the first configuration or fatal error.
  [[nodiscard]] Status Run();

  /// \brief Thread-safe, idempotent external shutdown trigger (the
  ///        engine failure hook and admin endpoints land here).
  void RequestShutdown();

 private:
  ServerStack(const ServeConfig& config,
              std::unique_ptr<TokenizerPool> tokenizers,
              std::unique_ptr<EngineCore> engine);

  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_SERVER_STACK_H_
