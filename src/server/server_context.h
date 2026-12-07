#ifndef INFERX_SERVER_SERVER_CONTEXT_H_
#define INFERX_SERVER_SERVER_CONTEXT_H_

#include <atomic>
#include <cstddef>
#include <functional>
#include <string>

#include "inferx/config/server_config.h"
#include "inferx/sampling/sampling_params.h"

namespace inferx::server {

class EngineCore;
class TokenizerPool;

/// \brief Shutdown lifecycle phase; transitions in docs/server_design.md §8.2.
enum class ShutdownPhase : std::uint8_t {
  kRunning = 0,  ///< Serving normally.
  kDraining,     ///< New inference rejected (503); in-flight requests finish.
  kCancelling,   ///< Remaining sessions cancelled; engine aborting all.
  kEngineStop,   ///< Engine thread draining/exiting.
  kQuit,         ///< Drogon quitting; teardown.
};

/// \brief Shared, read-mostly services and admission state for the serving
///        stack.
///
/// Constructed and populated by RunServe before the HTTP frontend starts;
/// members are immutable after startup except the atomics. The statically
/// registered Drogon controllers reach it through Instance(), which is
/// valid strictly between RunServe's context construction and destruction
/// (handlers only run inside that window because it nests app().run()).
class ServerContext {
 public:
  /// \brief Process-wide instance; set by RunServe before app().run(),
  ///        cleared in the destructor. Null before startup.
  static ServerContext* Instance() noexcept { return instance_; }

  ServerConfig config;             ///< Immutable copy of the serving config.
  sampling::SamplingParams default_sampling;  ///< Request sampling defaults
                                              ///< (ServeConfig member, copied
                                              ///< by RunServe).
  std::string served_model_name;   ///< ModelConfig::ServedName().
  std::int64_t model_max_len = 0;  ///< Effective context length in tokens.

  EngineCore* engine = nullptr;     ///< Owned by RunServe; not null while
                                    ///< serving.
  TokenizerPool* tokenizers = nullptr;  ///< Owned by RunServe.

  /// \brief Admission counter for max_inflight_requests. Incremented by
  ///        handlers after validation; decremented by the handler
  ///        coroutine's RAII guard at co_return (all exits).
  std::atomic<std::size_t> inflight{0};

  /// \brief Shutdown phase. Inference handlers reject with 503 once this
  ///        leaves kRunning; /health reports draining.
  std::atomic<ShutdownPhase> shutdown{ShutdownPhase::kRunning};

  /// \brief Marshals shutdown initiation onto the main loop; wired by
  ///        RunServe. Thread-safe to call from any thread (used by the
  ///        engine-failure path).
  std::function<void()> begin_shutdown;

  ServerContext() = default;
  ServerContext(const ServerContext&) = delete;
  ServerContext& operator=(const ServerContext&) = delete;

  ~ServerContext() {
    if (instance_ == this) instance_ = nullptr;
  }

 private:
  friend ServerContext* AttachServerContextInstance(ServerContext* context);
  static ServerContext* instance_;
};

/// \brief Installs `context` as the process-wide ServerContext. Called
///        only by RunServe, immediately before app().run().
ServerContext* AttachServerContextInstance(ServerContext* context);

}  // namespace inferx::server

#endif  // INFERX_SERVER_SERVER_CONTEXT_H_
