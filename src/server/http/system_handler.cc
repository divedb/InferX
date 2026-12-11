#include "http/system_handler.h"

#include <utility>

#include "json/json.h"

#include "http/openai_format.h"
#include "http/respond.h"
#include "server/server_state.h"
#include "server/serving_types.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

// ---------------------------------------------------------------------------
// ModelsHttpHandler

ModelsHttpHandler::ModelsHttpHandler(std::string served_model_name)
    : served_model_name_(std::move(served_model_name)) {}

async_simple::coro::Lazy<void> ModelsHttpHandler::Handle(
    coro_http_request&, coro_http_response& response) {
  SetJson(response, cin::status_type::ok,
          openai::ModelsJson(served_model_name_, NowUnixSeconds()));
  co_return;
}

// ---------------------------------------------------------------------------
// HealthHttpHandler

HealthHttpHandler::HealthHttpHandler(ServerState* state) : state_(state) {}

async_simple::coro::Lazy<void> HealthHttpHandler::Handle(
    coro_http_request&, coro_http_response& response) {
  const bool running = !state_->draining();
  response.set_status(running ? cin::status_type::ok
                              : cin::status_type::service_unavailable);
  response.add_header("Content-Type", "application/json");
  response.set_content(running ? R"({"status":"ok"})"
                               : R"({"status":"draining"})");
  co_return;
}

// ---------------------------------------------------------------------------
// MetricsHttpHandler

MetricsHttpHandler::MetricsHttpHandler(ServerState* state) : state_(state) {}

async_simple::coro::Lazy<void> MetricsHttpHandler::Handle(
    coro_http_request&, coro_http_response& response) {
  Json::Value body;
  Json::Value server;
  server["inflight"] = static_cast<Json::UInt64>(state_->inflight());
  body["server"] = server;
  SetJson(response, cin::status_type::ok,
          Json::writeString(Json::StreamWriterBuilder{}, body));
  co_return;
}

}  // namespace inferx::server::http
