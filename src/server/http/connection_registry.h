#ifndef INFERX_SERVER_HTTP_CONNECTION_REGISTRY_H_
#define INFERX_SERVER_HTTP_CONNECTION_REGISTRY_H_

#include <memory>
#include <vector>

#include "drogon/HttpRequest.h"
#include "server/request_session.h"

namespace inferx::server::http {

/// \brief Per-connection session list, stored as the TcpConnection's
///        context (docs/server_design.md §4.6).
using ConnectionSessions = std::vector<std::weak_ptr<RequestSession>>;

/// \brief Installs the global connect/disconnect callback. Call once from
///        HttpServer::Configure before app().run(). On disconnect every
///        live session of that connection is cancelled — the callback and
///        the handlers run on the same (connection's) loop, so there is
///        no registration race.
void SetupConnectionCallback();

/// \brief Registers `session` with the request's connection so a client
///        disconnect cancels it. Handler (connection loop) only.
void RegisterSessionWithConnection(const drogon::HttpRequestPtr& request,
                                   std::shared_ptr<RequestSession> session);

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_CONNECTION_REGISTRY_H_
