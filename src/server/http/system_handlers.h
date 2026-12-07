#ifndef INFERX_SERVER_HTTP_SYSTEM_HANDLERS_H_
#define INFERX_SERVER_HTTP_SYSTEM_HANDLERS_H_

#include <functional>

#include "drogon/HttpController.h"
#include "drogon/HttpRequest.h"
#include "drogon/HttpResponse.h"

namespace inferx::server::http {

/// \brief GET /health and GET /metrics — liveness and JSON stats.
class SystemController : public drogon::HttpController<SystemController, false> {
 public:
  METHOD_LIST_BEGIN
  ADD_METHOD_TO(SystemController::Health, "/health", drogon::Get);
  ADD_METHOD_TO(SystemController::Metrics, "/metrics", drogon::Get);
  METHOD_LIST_END

  void Health(const drogon::HttpRequestPtr& request,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void Metrics(const drogon::HttpRequestPtr& request,
               std::function<void(const drogon::HttpResponsePtr&)>&& callback);
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_SYSTEM_HANDLERS_H_
