#ifndef INFERX_SERVER_HTTP_ROUTES_H_
#define INFERX_SERVER_HTTP_ROUTES_H_

#include "router.h"

namespace inferx::server::http {

class Handlers;

/// \brief The standard route table over the handler set: every /v1
///        endpoint and /metrics behind bearer auth, /health open for
///        probes. The composition root calls this once and hands the
///        result to HttpServer (docs/server_design.md §12.2).
Router BuildRoutes(Handlers& handlers);

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_ROUTES_H_
