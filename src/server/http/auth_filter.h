#ifndef INFERX_SERVER_HTTP_AUTH_FILTER_H_
#define INFERX_SERVER_HTTP_AUTH_FILTER_H_

#include <string>
#include <vector>

#include "drogon/HttpFilter.h"

namespace inferx::server::http {

/// \brief Bearer-token guard for the /v1 routes plus the approximate
///        header-size check (docs/server_design.md §4.3, §4.8).
///
/// Constructed with the configured API keys; an empty key list disables
/// auth (ServerConfig semantics). Registered explicitly
/// (HttpFilter<T, false>) so the keys are injected, and applied to routes
/// by the "BearerAuthFilter" name constraint.
class BearerAuthFilter : public drogon::HttpFilter<BearerAuthFilter, false> {
 public:
  BearerAuthFilter(std::vector<std::string> api_keys,
                   std::size_t header_limit);

  void doFilter(const drogon::HttpRequestPtr& req,
                drogon::FilterCallback&& fcb,
                drogon::FilterChainCallback&& fccb) override;

 private:
  std::vector<std::string> api_keys_;
  std::size_t header_limit_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_AUTH_FILTER_H_
