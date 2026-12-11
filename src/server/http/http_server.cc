#include "http/http_server.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "asio/signal_set.hpp"
#include "inferx/core/logging.h"
#include "ylt/coro_http/coro_http_server.hpp"

#include "http/openai_format.h"
#include "http/router.h"
#include "server/server_state.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

namespace {

/// Fills a plain JSON response in place (mount-time rejects answer
/// through the OpenAI error shape, same as the endpoint handlers).
void SetJson(coro_http_response& response, cin::status_type status,
             std::string body) {
  response.set_status(status);
  response.add_header("Content-Type", "application/json");
  response.set_content(std::move(body));
}

}  // namespace

/// \brief Bearer-token guard plus approximate header-size check,
///        attached per route as a coro_http aspect: `before()` returning
///        false rejects the request with the response already filled in.
///        An empty key list disables auth.
///
///        Relocated from handlers.{h,cc} in the Step 1 refactor: it is
///        a mount-time transport policy applied by HttpServer, not
///        endpoint logic.
class BearerAuthAspect {
 public:
  BearerAuthAspect(std::vector<std::string> api_keys, std::size_t header_limit)
      : api_keys_(std::move(api_keys)), header_limit_(header_limit) {}

  BearerAuthAspect(const BearerAuthAspect&) = default;
  BearerAuthAspect& operator=(const BearerAuthAspect&) = default;

  bool before(coro_http_request& req, coro_http_response& resp) const {
    std::size_t total = 0;
    for (const auto& header : req.get_headers()) {
      total += header.name.size() + header.value.size() + 4;
    }
    if (total > header_limit_) {
      SetJson(resp, cin::status_type::request_header_fields_too_large,
              openai::ErrorBody("request header too large",
                                "invalid_request_error", ""));
      return false;
    }
    if (api_keys_.empty()) {
      return true;  // Auth disabled.
    }

    constexpr std::string_view kPrefix = "Bearer ";
    std::string_view token = req.get_header_value("Authorization");
    if (token.substr(0, kPrefix.size()) == kPrefix) {
      token = token.substr(kPrefix.size());
      for (const auto& key : api_keys_) {
        if (key.size() == token.size() &&
            __builtin_memcmp(key.data(), token.data(), token.size()) == 0) {
          return true;
        }
      }
    }
    SetJson(resp, cin::status_type::unauthorized,
            openai::ErrorBody("invalid API key", "invalid_request_error",
                              "invalid_api_key"));
    resp.add_header("WWW-Authenticate", "Bearer");
    return false;
  }

 private:
  std::vector<std::string> api_keys_;
  std::size_t header_limit_;
};

class HttpServer::Impl {
 public:
  Impl(ServerConfig config, Router router, ServerState& state)
      : config_(std::move(config)),
        router_(std::move(router)),
        state_(state),
        server_(config_.io_threads, config_.api.port, config_.api.host) {
    // Construction errors are reported by Run() — constructors cannot
    // return a Status.
    if (Status status = config_.Validate(); !status.ok()) {
      init_status_ = status;
      return;
    }
    ConfigureTransport();
    MountRoutes();
  }

  ~Impl() {
    if (shutdown_thread_.joinable()) shutdown_thread_.join();
  }

  Status Run() {
    if (!init_status_.ok()) return init_status_;

    // Signal watcher: asio signal_set on a dedicated io_context/thread;
    // both SIGINT and SIGTERM trigger a graceful drain.
    asio::io_context signal_ctx;
    asio::signal_set signals(signal_ctx, SIGINT, SIGTERM);
    signals.async_wait(
        [impl = this](const std::error_code&, int) { impl->Shutdown(); });
    std::thread signal_thread([&signal_ctx] { signal_ctx.run(); });

    const std::error_code ec = server_.sync_start();  // Blocks until stop().

    signal_ctx.stop();
    signal_thread.join();
    if (shutdown_thread_.joinable()) shutdown_thread_.join();
    // A normal stop surfaces as operation_aborted on the accept loop —
    // only anything else is a failure.
    if (ec && ec != asio::error::operation_aborted) {
      return absl::UnknownError("coro_http_server: " + ec.message());
    }
    return OkStatus();
  }

  /// Thread-safe, idempotent: reject new work, wait (up to
  /// drain_timeout) for in-flight coroutines, then stop the server (the
  /// stop closes remaining connections and joins the IO pool — safe only
  /// after the drain, hence the ordering).
  void Shutdown() {
    bool expected = false;
    if (!shutdown_started_.compare_exchange_strong(expected, true)) return;
    state_.BeginDrain();
    INFERX_LOG(INFO) << "shutdown: draining " << state_.inflight()
                     << " in-flight requests";
    shutdown_thread_ = std::thread([this] {
      const auto deadline =
          std::chrono::steady_clock::now() + config_.drain_timeout;
      while (state_.inflight() > 0 &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      server_.stop();
    });
  }

 private:
  /// Transport-level configuration. Not mapped here: header_read and
  /// body_read timeouts have no coro_http setter; queue_wait/request/
  /// stream_write timeouts belong to the engine request lifecycle (armed
  /// via TaskPoster); max_connections has no coro_http cap (connection
  /// growth is bounded by max_inflight_requests instead).
  void ConfigureTransport() {
    server_.set_max_http_body_size(
        static_cast<std::int64_t>(config_.body_limit));
    // coro_http's idle check is time-since-last-read/write; a long
    // prefill with no outbound writes must not trip it, so floor the
    // keepalive timeout at the request timeout. The check re-arms on a
    // fixed period and stop() only flags it (no cancel), so keep the
    // period short — it bounds the final stop() wait. Order matters:
    // the duration must be set before the timer arms.
    server_.set_check_duration(std::chrono::seconds(1));
    server_.set_timeout_duration(
        std::max(config_.keepalive_idle_timeout, config_.request_timeout));
    INFERX_LOG(INFO) << "coro_http frontend configured: "
                     << config_.api.host << ":" << config_.api.port
                     << " io_threads=" << config_.io_threads;
  }

  /// Mounts one entry with a compile-time method; the runtime
  /// (method × auth) dispatch expands into coro_http's template
  /// parameters here.
  template <cin::http_method Method>
  void MountOne(const Router::Entry& entry, const BearerAuthAspect& auth) {
    if (entry.require_auth) {
      server_.set_http_handler<Method>(entry.path, entry.invoke, auth);
    } else {
      server_.set_http_handler<Method>(entry.path, entry.invoke);
    }
  }

  void MountRoutes() {
    if (router_.entries().empty()) {
      init_status_ =
          InvalidArgumentError("HttpServer: route table must not be empty");
      return;
    }
    BearerAuthAspect auth{config_.api.api_keys, config_.header_limit};
    for (const Router::Entry& entry : router_.entries()) {
      switch (entry.method) {
        case cin::http_method::GET:
          MountOne<cin::http_method::GET>(entry, auth);
          break;
        case cin::http_method::POST:
          MountOne<cin::http_method::POST>(entry, auth);
          break;
        default:
          init_status_ = InvalidArgumentError(
              "HttpServer: unsupported route method for ", entry.path);
          return;
      }
    }
  }

  // Declaration order is a lifetime invariant: destruction runs in
  // reverse, so server_ (which joins the IO pool) dies BEFORE router_
  // (which owns the handlers the mounted routes invoke). Never declare
  // router_ after server_.
  ServerConfig config_;
  Router router_;
  ServerState& state_;
  cin::coro_http_server server_;
  Status init_status_ = OkStatus();
  std::atomic<bool> shutdown_started_{false};
  std::thread shutdown_thread_;
};

HttpServer::HttpServer(ServerConfig config, Router router, ServerState& state)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(router),
                                   state)) {}

HttpServer::~HttpServer() = default;

Status HttpServer::Run() { return impl_->Run(); }

void HttpServer::Shutdown() { impl_->Shutdown(); }

}  // namespace inferx::server::http
