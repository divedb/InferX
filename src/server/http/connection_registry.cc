#include "http/connection_registry.h"

#include "drogon/HttpAppFramework.h"

namespace inferx::server::http {

void SetupConnectionCallback() {
  drogon::app().setConnectionCallback(
      [](const trantor::TcpConnectionPtr& connection) {
        if (connection->connected()) return;
        auto sessions = connection->getContext<ConnectionSessions>();
        if (sessions == nullptr) return;
        for (auto& weak : *sessions) {
          if (auto session = weak.lock()) {
            session->Cancel(SessionCancelReason::kClientGone);
          }
        }
        sessions->clear();
      });
}

void RegisterSessionWithConnection(
    const drogon::HttpRequestPtr& request,
    std::shared_ptr<RequestSession> session) {
  auto connection = request->getConnectionPtr().lock();
  if (connection == nullptr) return;  // No live connection (unit tests).
  auto sessions = connection->getContext<ConnectionSessions>();
  if (sessions == nullptr) {
    sessions = std::make_shared<ConnectionSessions>();
    connection->setContext(sessions);
  }
  sessions->push_back(std::move(session));
}

}  // namespace inferx::server::http
