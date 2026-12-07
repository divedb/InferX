#include "http/http_server.h"

#include <atomic>
#include <memory>
#include <utility>

#include "drogon/HttpAppFramework.h"
#include "inferx/config/server_config.h"
#include "inferx/core/logging.h"
#include "server/engine_core.h"
#include "server/server_context.h"
#include "trantor/net/EventLoop.h"

#include "http/auth_filter.h"
#include "http/connection_registry.h"
#include "http/openai_handlers.h"
#include "http/system_handlers.h"

namespace inferx::server::http {

namespace {

/// Idempotence latch for the shutdown sequence.
std::atomic<bool> g_shutdown_started{false};

ServerContext* g_context = nullptr;  // For signal handlers (set pre-run).

/// \brief Cancels remaining sessions, stops the engine, quits Drogon —
///        the kCancelling→kQuit tail of the state machine. Runs on the
///        main loop.
void FinishShutdown(ServerContext& context) {
  if (context.shutdown.load() >= ShutdownPhase::kEngineStop) return;
  context.shutdown.store(ShutdownPhase::kEngineStop);

  // Abort everything still alive; sessions finish through their terminals.
  if (context.engine != nullptr) context.engine->AbortAll();

  // Stop the engine thread. Joining may block for the remainder of the
  // current GPU step — bounded and acceptable at shutdown (the engine
  // thread exits after the step's fan-out).
  if (context.engine != nullptr) {
    context.engine->RequestStop();
    context.engine->WaitStopped();
  }

  context.shutdown.store(ShutdownPhase::kQuit);
  drogon::app().quit();
}

/// \brief The drain watchdog: waits for inflight to reach zero (polled)
///        or the drain deadline, then finishes. Runs on the main loop.
void FinishWhenDrained(ServerContext& context) {
  if (context.shutdown.load() != ShutdownPhase::kDraining) return;
  const std::size_t inflight = context.inflight.load();
  if (inflight == 0) {
    FinishShutdown(context);
    return;
  }
  // Poll while draining; the absolute deadline is armed separately.
  drogon::app().getLoop()->runAfter(
      0.2, [&context] { FinishWhenDrained(context); });
}

}  // namespace

Status HttpServer::Configure(ServerContext& context) {
  auto& app = drogon::app();
  const ServerConfig& config = context.config;

  app.setThreadNum(config.io_threads);
  app.addListener(config.api.host, config.api.port);
  app.setClientMaxBodySize(config.body_limit);
  app.setClientMaxMemoryBodySize(
      std::min<std::size_t>(config.body_limit, 1024 * 1024));
  app.setMaxConnectionNum(config.max_connections);
  app.setIdleConnectionTimeout(
      static_cast<std::uint32_t>(config.keepalive_idle_timeout.count()));

  app.registerFilter(std::make_shared<BearerAuthFilter>(
      config.api.api_keys, config.header_limit));
  app.registerController(std::make_shared<ChatCompletionsController>());
  app.registerController(std::make_shared<CompletionsController>());
  app.registerController(std::make_shared<ModelsController>());
  app.registerController(std::make_shared<SystemController>());

  SetupConnectionCallback();

  g_context = &context;
  g_shutdown_started.store(false);
  const auto begin = [] {
    if (g_context != nullptr) BeginShutdown(*g_context);
  };
  app.setTermSignalHandler(begin);
  app.setIntSignalHandler(begin);

  // Transport-level read settings have no Drogon knobs (§4.8): log when
  // non-default values were configured so operators are not surprised.
  if (config.header_read_timeout != std::chrono::seconds{10} ||
      config.body_read_timeout != std::chrono::seconds{30} ||
      config.max_read_ahead_bytes != 16384) {
    INFERX_LOG(INFO)
        << "header/body read timeouts and max_read_ahead_bytes are owned "
           "by the transport (trantor); configured values are not applied";
  }

  INFERX_LOG(INFO) << "drogon frontend configured: "
                   << config.api.host << ":" << config.api.port
                   << " io_threads=" << config.io_threads;
  return OkStatus();
}

void HttpServer::Run() { drogon::app().run(); }

void HttpServer::BeginShutdown(ServerContext& context) {
  bool expected = false;
  if (!g_shutdown_started.compare_exchange_strong(expected, true)) return;

  // Signals can arrive on any thread; the sequence runs on the main loop
  // so it is serialized with FinishWhenDrained/FinishShutdown.
  drogon::app().getLoop()->queueInLoop([&context] {
    if (context.shutdown.load() != ShutdownPhase::kRunning) return;
    context.shutdown.store(ShutdownPhase::kDraining);
    INFERX_LOG(INFO) << "shutdown: draining "
                     << context.inflight.load() << " in-flight requests";
    // Absolute drain deadline (§8.2): cancel whatever remains.
    drogon::app().getLoop()->runAfter(
        static_cast<double>(context.config.drain_timeout.count()),
        [&context] {
          if (context.shutdown.load() == ShutdownPhase::kDraining) {
            FinishShutdown(context);
          }
        });
    FinishWhenDrained(context);
  });
}

}  // namespace inferx::server::http
