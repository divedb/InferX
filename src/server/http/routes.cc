#include "http/routes.h"

#include <utility>

#include "http/handlers.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

Router BuildRoutes(Handlers& handlers) {
  Router routes;
  Handlers* h = &handlers;

  // ---- POST /v1/... (coroutine handlers) --------------------------

  routes.Add(
      cin::http_method::POST, "/v1/chat/completions", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        co_await h->Chat(req, resp);
      });

  routes.Add(
      cin::http_method::POST, "/v1/completions", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        co_await h->Text(req, resp);
      });

  routes.Add(
      cin::http_method::POST, "/v1/tokenize", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        co_await h->Tokenize(req, resp);
      });

  routes.Add(
      cin::http_method::POST, "/v1/detokenize", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        co_await h->Detokenize(req, resp);
      });

  routes.Add(
      cin::http_method::POST, "/v1/embeddings", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        co_await h->Embedding(req, resp);
      });

  // ---- GET (synchronous handlers wrapped into the uniform
  //      coroutine signature) -----------------------------------------

  routes.Add(
      cin::http_method::GET, "/v1/models", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        h->Models(req, resp);
        co_return;
      });

  // /health stays open for probes.
  routes.Add(
      cin::http_method::GET, "/health", /*require_auth=*/false,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        h->Health(req, resp);
        co_return;
      });

  routes.Add(
      cin::http_method::GET, "/metrics", /*require_auth=*/true,
      [h](coro_http_request& req,
          coro_http_response& resp) -> async_simple::coro::Lazy<void> {
        h->Metrics(req, resp);
        co_return;
      });

  return routes;
}

}  // namespace inferx::server::http
