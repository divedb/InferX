#ifndef INFERX_SERVER_HTTP_RESPOND_H_
#define INFERX_SERVER_HTTP_RESPOND_H_

#include <string>
#include <utility>

#include "inferx/core/status.h"
#include "server/serving_types.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;

/// \brief Shared response helpers for the endpoint handlers: JSON
///        bodies, OpenAI error mapping, and status-code translation.
///        Pure functions — no state, safe from any handler coroutine.

/// \brief Fills a plain JSON response in place.
void SetJson(coro_http_response& response, cinatra::status_type status,
             std::string body);

/// \brief Fills an OpenAI-shaped error body in place.
void SetError(coro_http_response& response, cinatra::status_type status,
              const Status& error);

/// \brief 503 "server overloaded" with Retry-After (admission and
///         drain rejections).
void SetOverloaded(coro_http_response& response);

/// \brief Engine-side errors → HTTP status (sampling/queue/abort
///        classes).
cinatra::status_type HttpCodeFor(const Status& status);

/// \brief Encode-phase errors: queue-full answers 503, everything else
///        is a bad request (docs/server_design.md error table).
cinatra::status_type EncodeErrorStatus(const Status& status);

/// \brief Session failure → clean HTTP response (docs/server_design.md
///        error table): admission → 503 + Retry-After; encode →
///        queue-full 503 / else 400; context length → 400; engine →
///        mapped status. Used when the failure surfaces before
///        streaming headers commit.
void RespondSessionFailure(coro_http_response& response,
                           SessionFailurePhase failure, const Status& error);

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_RESPOND_H_
