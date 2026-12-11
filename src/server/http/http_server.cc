#include "http/http_server.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <optional>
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
    // The configuration is validated by the CLI/config layer (and
    // ServerStack::Create) before construction; this assert is the
    // checked-build invariant, not a validation path. Constructors
    // cannot return a Status.
    assert(config_.Validate().ok());
    ConfigureTransport();
    RegisterRoutes();
  }

  ~Impl() {
    StopSignals();
    if (shutdown_thread_.joinable()) shutdown_thread_.join();
  }

  Status Run() {
    RegisterSignals();

    const std::error_code ec = server_.sync_start();  // Blocks until stop().

    StopSignals();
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
  /// Arms the SIGINT/SIGTERM watcher: a signal_set on a dedicated
  /// io_context run by its own thread; both signals trigger Shutdown()
  /// (the graceful drain). Run()-only, paired with StopSignals() —
  /// the set is created lazily so asio's signal registration happens
  /// exactly when serving starts, as before.
  void RegisterSignals() {
    signals_.emplace(signal_ctx_, SIGINT, SIGTERM);
    signals_->async_wait(
        [impl = this](const std::error_code&, int) { impl->Shutdown(); });
    signal_thread_ = std::thread([this] { signal_ctx_.run(); });
  }

  /// Stops the signal watcher and joins its thread. Idempotent.
  void StopSignals() {
    signal_ctx_.stop();  // No-op when never run.
    if (signal_thread_.joinable()) signal_thread_.join();
  }

  /// Transport-level configuration, grounded in coro_http's semantics
  /// (defaults in brackets):
  ///
  /// - Body cap [INT64_MAX, i.e. uncapped]: body_limit is our
  ///   deliberate DoS bound (ServerConfig::body_limit).
  /// - Idle timeout [disabled]: coro_http never starts the idle check
  ///   unless set_timeout_duration(> 0) is called — setting it is what
  ///   enables keep-alive reclamation at all. Floored at
  ///   request_timeout: the connection layer cannot tell "idle between
  ///   requests" from "busy generating with no outbound writes", and a
  ///   buffered generation can run for minutes without a write.
  /// - Check period [15 s]: the idle timer re-arms every
  ///   check_duration_ and stop() does not cancel the pending wait
  ///   (stop_timer_ is only observed at expiry), so the pending period
  ///   bounds the post-drain shutdown latency — 1 s keeps every
  ///   shutdown fast without changing reclamation at a 600 s threshold.
  ///   Order matters: check_duration_ must be set before the timer
  ///   arms (set_timeout_duration starts it).
  /// - Not mapped here: header_read and body_read timeouts (no
  ///   coro_http setter); queue_wait/request/stream_write timeouts
  ///   belong to the engine request lifecycle (armed via TaskPoster);
  ///   max_connections has no coro_http cap (connection growth is
  ///   bounded by max_inflight_requests instead).
  void ConfigureTransport() {
    server_.set_max_http_body_size(
        static_cast<std::int64_t>(config_.body_limit));
    server_.set_check_duration(std::chrono::seconds(1));
    server_.set_timeout_duration(
        std::max(config_.keepalive_idle_timeout, config_.request_timeout));
    INFERX_LOG(INFO) << "coro_http frontend configured: "
                     << config_.api.host << ":" << config_.api.port
                     << " io_threads=" << config_.io_threads;
  }

  /// Registers one entry with a compile-time method; the runtime
  /// (method × auth) dispatch expands into coro_http's template
  /// parameters here.
  template <cin::http_method Method>
  void RegisterRoute(const Router::Entry& entry, const BearerAuthAspect& auth) {
    if (entry.require_auth) {
      server_.set_http_handler<Method>(entry.path, entry.invoke, auth);
    } else {
      server_.set_http_handler<Method>(entry.path, entry.invoke);
    }
  }

  void RegisterRoutes() {
    // Invariants guaranteed by the assembly (routes.cc): a non-empty
    // table of GET/POST entries. Asserted, not runtime-validated.
    assert(!router_.entries().empty());
    BearerAuthAspect auth{config_.api.api_keys, config_.header_limit};
    for (const Router::Entry& entry : router_.entries()) {
      switch (entry.method) {
        case cin::http_method::GET:
          RegisterRoute<cin::http_method::GET>(entry, auth);
          break;
        case cin::http_method::POST:
          RegisterRoute<cin::http_method::POST>(entry, auth);
          break;
        default:
          assert(false && "HttpServer: unsupported route method");
          break;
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
  std::atomic<bool> shutdown_started_{false};
  std::thread shutdown_thread_;
  // Signal watcher state: armed by RegisterSignals (Run-only), torn
  // down by StopSignals before anything else unwinds. Declaration
  // order matters: the thread joins first, and the signal_set (which
  // references the io_context) dies before it.
  asio::io_context signal_ctx_;
  std::optional<asio::signal_set> signals_;
  std::thread signal_thread_;
};

HttpServer::HttpServer(ServerConfig config, Router router, ServerState& state)
    : impl_(std::make_unique<Impl>(std::move(config), std::move(router),
                                   state)) {}

HttpServer::~HttpServer() = default;

Status HttpServer::Run() { return impl_->Run(); }

void HttpServer::Shutdown() { impl_->Shutdown(); }

}  // namespace inferx::server::http
