#ifndef INFERX_CONFIG_SERVER_CONFIG_H_
#define INFERX_CONFIG_SERVER_CONFIG_H_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <thread>

#include "nlohmann/json_fwd.hpp"

#include "inferx/config/api_server_config.h"
#include "inferx/core/status.h"

namespace inferx {

/// \brief All tunables of the serving frontend: network and auth settings,
///        executors, limits, and timeouts.
///
/// All sizes are bytes or element counts as named; all timeouts use the
/// monotonic clock and are integer seconds in JSON. Values come from
/// `inferx serve` flags, a JSON document (FromJson), and environment
/// overrides (MergeEnvironmentOverrides).
struct ServerConfig {
  /// Listen address, port, and bearer API keys guarding /v1 and /metrics;
  /// empty api_keys disables auth.
  /// EXAMPLE: --api-key secret
  ApiServerConfig api;

  /// I/O threads running the accept loop, session coroutines, parsing, and
  /// timers; the default is capped at 4.
  /// EXAMPLE: "io_threads": 4
  std::size_t io_threads =
      std::min<std::size_t>(4, std::max(1u, std::thread::hardware_concurrency()));

  /// Worker threads preparing prompts (chat-template rendering and
  /// tokenization); each worker owns a private tokenizer instance.
  /// EXAMPLE: --tokenizer-workers 2
  std::size_t tokenizer_workers = 2;

  /// Maximum prompt-preparation jobs waiting for a worker; beyond it,
  /// requests fail fast with 503 instead of queueing.
  /// EXAMPLE: --tokenizer-queue-limit 64
  std::size_t tokenizer_queue_limit = 64;

  /// Maximum simultaneously open connections; excess accepts are closed
  /// with a best-effort 503 and counted.
  /// EXAMPLE: "max_connections": 4096
  std::size_t max_connections = 4096;

  /// Maximum inference requests admitted at once — preparing, streaming,
  /// or cancelled but not yet released; excess requests get 503 with
  /// Retry-After.
  /// EXAMPLE: "max_inflight_requests": 512
  std::size_t max_inflight_requests = 512;

  /// Maximum HTTP header bytes per request; larger is rejected with 431.
  /// EXAMPLE: "header_limit": 16384
  std::size_t header_limit = 16 * 1024;

  /// Maximum request body bytes; larger is rejected with 413. Sized
  /// for agent traffic — long-context prompts plus tool schemas (a
  /// 1M-token prompt is 4-6 MB of JSON by itself) and, later,
  /// multimodal content — which the old 4 MiB default already
  /// rejected. coro_http itself is uncapped (INT64_MAX): this field
  /// is the deliberate DoS bound.
  /// EXAMPLE: "body_limit": 33554432
  std::size_t body_limit = 32 * 1024 * 1024;

  /// Default completions max_tokens when both the request and the
  /// checkpoint are silent (the OpenAI completions default).
  /// EXAMPLE: "default_completion_max_tokens": 16
  std::uint32_t default_completion_max_tokens = 16;

  /// Idle time a keep-alive connection may wait for the next request
  /// before being closed silently.
  /// EXAMPLE: "keepalive_idle_timeout": 60
  std::chrono::seconds keepalive_idle_timeout{60};

  /// Total per-request budget; expiry answers 504 before the headers are
  /// committed, or an in-stream error event after.
  /// EXAMPLE: "request_timeout": 600
  std::chrono::seconds request_timeout{600};

  /// Grace period for in-flight requests to finish after a shutdown signal
  /// before they are cancelled.
  /// EXAMPLE: "drain_timeout": 30
  std::chrono::seconds drain_timeout{30};

  /// \brief Range and consistency checks for every field.
  ///
  /// \return OK, or kInvalidArgument naming the offending field.
  [[nodiscard]] Status Validate() const;

  /// \brief Parses a configuration object. Field names are the struct field
  ///        names; durations are integer seconds; the `api` sub-object
  ///        carries host/port/api_keys. Unknown keys are rejected (typo
  ///        safety), wrong types are rejected, absent keys keep defaults.
  ///
  /// \param json Configuration object.
  /// \return     The parsed configuration, or kInvalidArgument.
  static StatusOr<ServerConfig> FromJson(const nlohmann::json& json);

  /// \brief Serializes the full configuration; FromJson(ToJson(c)) == c for
  ///        any valid c.
  ///
  /// \return The configuration as a JSON object.
  [[nodiscard]] nlohmann::json ToJson() const;
};

/// \brief Merges environment overrides into `config`.
///
/// \param config Configuration to update in place. INFERX_API_KEY appends a
///               non-empty bearer key alongside --api-key values.
void MergeEnvironmentOverrides(ServerConfig* config);

}  // namespace inferx

#endif  // INFERX_CONFIG_SERVER_CONFIG_H_
