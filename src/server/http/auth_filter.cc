#include "http/auth_filter.h"

#include "absl/strings/match.h"
#include "drogon/HttpRequest.h"
#include "drogon/HttpResponse.h"
#include "server/openai_protocol.h"

namespace inferx::server::http {

namespace {

drogon::HttpResponsePtr MakeError(drogon::HttpStatusCode code,
                                  std::string_view message,
                                  std::string_view type) {
  auto response = drogon::HttpResponse::newHttpResponse();
  response->setStatusCode(code);
  response->setContentTypeCode(drogon::CT_APPLICATION_JSON);
  response->setBody(openai::ErrorBody(message, type, ""));
  return response;
}

}  // namespace

BearerAuthFilter::BearerAuthFilter(std::vector<std::string> api_keys,
                                   std::size_t header_limit)
    : api_keys_(std::move(api_keys)), header_limit_(header_limit) {}

void BearerAuthFilter::doFilter(const drogon::HttpRequestPtr& req,
                                drogon::FilterCallback&& fcb,
                                drogon::FilterChainCallback&& fccb) {
  // Approximate header-size enforcement (no Drogon knob exists; trantor's
  // parser has its own internal bound — docs/server_design.md §4.8).
  std::size_t header_bytes = 0;
  for (const auto& [name, value] : req->getHeaders()) {
    header_bytes += name.size() + value.size() + 4;
  }
  if (header_bytes > header_limit_) {
    fcb(MakeError(drogon::k431RequestHeaderFieldsTooLarge,
                  "request headers too large", "invalid_request_error"));
    return;
  }

  if (api_keys_.empty()) {  // Auth disabled.
    fccb();
    return;
  }
  const auto& auth = req->getHeader("Authorization");
  constexpr std::string_view kBearer = "Bearer ";
  if (!auth.empty() && auth.size() > kBearer.size() &&
      absl::StartsWith(auth, kBearer)) {
    const std::string_view presented(auth.data() + kBearer.size(),
                                     auth.size() - kBearer.size());
    for (const auto& key : api_keys_) {
      if (presented.size() == key.size() &&
          absl::string_view(key) == presented) {
        fccb();
        return;
      }
    }
  }
  auto response = drogon::HttpResponse::newHttpResponse();
  response->setStatusCode(drogon::k401Unauthorized);
  response->addHeader("WWW-Authenticate", "Bearer");
  response->setContentTypeCode(drogon::CT_APPLICATION_JSON);
  response->setBody(openai::ErrorBody(
      "invalid API key", "invalid_request_error", "invalid_api_key"));
  fcb(response);
}

}  // namespace inferx::server::http
