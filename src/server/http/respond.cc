#include "http/respond.h"

#include "http/openai_format.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

void SetJson(coro_http_response& response, cin::status_type status,
             std::string body) {
  response.set_status(status);
  response.add_header("Content-Type", "application/json");
  response.set_content(std::move(body));
}

void SetError(coro_http_response& response, cin::status_type status,
              const Status& error) {
  SetJson(response, status,
          openai::ErrorBody(error.message(),
                            status == cin::status_type::bad_request
                                ? "invalid_request_error"
                                : "server_error",
                            ""));
}

void SetOverloaded(coro_http_response& response) {
  SetJson(response, cin::status_type::service_unavailable,
          openai::ErrorBody("server overloaded", "server_error", ""));
  response.add_header("Retry-After", "1");
}

cinatra::status_type HttpCodeFor(const Status& status) {
  switch (status.code()) {
    case absl::StatusCode::kInvalidArgument:
      return cin::status_type::bad_request;
    case absl::StatusCode::kResourceExhausted:
      return cin::status_type::too_many_requests;
    case absl::StatusCode::kUnavailable:
    case absl::StatusCode::kCancelled:
      return cin::status_type::service_unavailable;
    default:
      return cin::status_type::internal_server_error;
  }
}

cinatra::status_type EncodeErrorStatus(const Status& status) {
  return status.code() == absl::StatusCode::kResourceExhausted
             ? cin::status_type::service_unavailable
             : cin::status_type::bad_request;
}

void RespondSessionFailure(coro_http_response& response,
                           SessionFailurePhase failure, const Status& error) {
  switch (failure) {
    case SessionFailurePhase::kAdmission:
      SetOverloaded(response);
      return;
    case SessionFailurePhase::kEncode:
      SetError(response, EncodeErrorStatus(error), error);
      return;
    case SessionFailurePhase::kContextLength:
      SetError(response, cin::status_type::bad_request, error);
      return;
    case SessionFailurePhase::kEngine:
      SetError(response, HttpCodeFor(error), error);
      return;
    case SessionFailurePhase::kNone:
      SetError(response, cin::status_type::internal_server_error,
               InternalError("session ended without a terminal event"));
      return;
  }
}

}  // namespace inferx::server::http
