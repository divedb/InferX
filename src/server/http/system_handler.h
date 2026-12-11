#ifndef INFERX_SERVER_HTTP_SYSTEM_HANDLER_H_
#define INFERX_SERVER_HTTP_SYSTEM_HANDLER_H_

#include <string>

#include "async_simple/coro/Lazy.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http_handler.h"

namespace inferx::server {

class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief GET /v1/models — the served model listing.
class ModelsHttpHandler : public HttpHandler {
 public:
  explicit ModelsHttpHandler(std::string served_model_name);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  std::string served_model_name_;
};

/// \brief GET /health — 200 while running, 503 while draining; stays
///        open (no auth) for probes.
class HealthHttpHandler : public HttpHandler {
 public:
  /// \param state Drain phase source (must be non-null).
  explicit HealthHttpHandler(ServerState* state);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  ServerState* state_;
};

/// \brief GET /metrics — in-flight accounting (engine stats join via
///        InferenceService::Health in a later step).
class MetricsHttpHandler : public HttpHandler {
 public:
  /// \param state In-flight counter source (must be non-null).
  explicit MetricsHttpHandler(ServerState* state);

  async_simple::coro::Lazy<void> Handle(
      coro_http_request& request,
      coro_http_response& response) override;

 private:
  ServerState* state_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_SYSTEM_HANDLER_H_
