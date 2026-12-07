#include "http/system_handlers.h"

#include <memory>

#include "drogon/HttpAppFramework.h"
#include "json/json.h"
#include "server/engine_core.h"
#include "server/server_context.h"

namespace inferx::server::http {

void SystemController::Health(
    const drogon::HttpRequestPtr&,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
  auto* ctx = ServerContext::Instance();
  const bool running = ctx != nullptr && ctx->shutdown.load() ==
                                             ShutdownPhase::kRunning;
  Json::Value body;
  body["status"] = running ? "ok" : "draining";
  auto response = drogon::HttpResponse::newHttpJsonResponse(body);
  if (!running) response->setStatusCode(drogon::k503ServiceUnavailable);
  callback(response);
}

void SystemController::Metrics(
    const drogon::HttpRequestPtr&,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
  auto* ctx = ServerContext::Instance();
  SchedulerStats stats{};
  if (ctx != nullptr && ctx->engine != nullptr) {
    stats = ctx->engine->Stats();
  }
  Json::Value body;
  Json::Value scheduler;
  scheduler["num_running"] = stats.num_running;
  scheduler["num_waiting"] = stats.num_waiting;
  scheduler["kv_cache_usage"] = stats.kv_cache_usage;
  scheduler["steps"] = stats.steps;
  scheduler["scheduled_tokens_total"] = stats.scheduled_tokens_total;
  scheduler["num_finished"] = stats.num_finished;
  scheduler["num_rejected"] = stats.num_rejected;
  scheduler["num_preempted"] = stats.num_preempted;
  scheduler["prefix_queries"] = stats.prefix_queries;
  scheduler["prefix_hits"] = stats.prefix_hits;
  scheduler["prefix_queried_tokens"] =
      static_cast<Json::Int64>(stats.prefix_queried_tokens);
  scheduler["prefix_hit_tokens"] =
      static_cast<Json::Int64>(stats.prefix_hit_tokens);
  body["scheduler"] = scheduler;
  Json::Value server;
  if (ctx != nullptr) {
    server["inflight"] = static_cast<Json::UInt64>(
        ctx->inflight.load(std::memory_order_relaxed));
    server["connections"] =
        static_cast<Json::UInt64>(drogon::app().getConnectionCount());
  }
  body["server"] = server;
  callback(drogon::HttpResponse::newHttpJsonResponse(body));
}

}  // namespace inferx::server::http
