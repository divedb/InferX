#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "fake_tokenizer.h"
#include "inferx/sampling/sampling_params.h"
#include "server/http/http_server.h"
#include "server/http/routes.h"
#include "server/server_state.h"
#include "server/tokenizer_pool.h"
#include "ylt/coro_http/coro_http_client.hpp"

// End-to-end tests over the real coro_http frontend: a HttpServer backed
// by a FakeTokenizer pool and no engine — tokenize/detokenize/models/
// health serve for real, completion routes answer 503 (engine pending).
namespace inferx::server {
namespace {

using namespace std::chrono_literals;

using coro_http::coro_http_client;

/// \brief Owned HTTP call result. coro_http's resp_data::resp_body is a
///        view into the client's internal buffer, so the helpers copy
///        the body out before the local client is destroyed (the old
///        helpers returned a dangling view — TokenizeEndToEnd read
///        freed memory and failed nondeterministically-by-luck).
struct HttpResult {
  std::error_code net_err;
  int status = 0;
  std::string body;
};

ServerConfig TestConfig(std::uint16_t port) {
  ServerConfig config;
  config.api.host = "127.0.0.1";
  config.api.port = port;
  config.io_threads = 1;
  return config;
}

class HttpServerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto pool = TokenizerPool::CreateForTest(
        {std::make_shared<FakeTokenizer>()}, /*queue_limit=*/8);
    ASSERT_TRUE(pool.ok()) << pool.status();
    pool_ = std::move(*pool);
    ServerConfig config = TestConfig(kPort);
    state_ = std::make_unique<ServerState>(config.max_inflight_requests);
    http::HandlerDeps deps;
    deps.tokenizers = pool_.get();
    deps.engine = nullptr;
    deps.state = state_.get();
    deps.served_model_name = "test-model";
    deps.default_completion_max_tokens =
        config.default_completion_max_tokens;
    server_ = std::make_unique<http::HttpServer>(
        config, http::BuildRoutes(deps), *state_);
    serve_thread_ = std::thread([this] { run_status_ = server_->Run(); });
    ASSERT_NO_FATAL_FAILURE(WaitReady());
  }

  void TearDown() override {
    server_->RequestShutdown();
    if (serve_thread_.joinable()) serve_thread_.join();
    EXPECT_TRUE(run_status_.ok()) << run_status_;
    server_.reset();
    state_.reset();
    pool_.reset();
  }

  HttpResult Get(const std::string& path,
                 const std::string& auth = std::string()) {
    coro_http_client client;
    if (!auth.empty()) {
      client.add_header("Authorization", "Bearer " + auth);
    }
    auto result = client.get("http://127.0.0.1:" +
                             std::to_string(static_cast<int>(kPort)) + path);
    return HttpResult{result.net_err, result.status,
                      std::string(result.resp_body)};
  }

  HttpResult Post(const std::string& path, const std::string& body,
                  const std::string& auth = std::string()) {
    coro_http_client client;
    if (!auth.empty()) {
      client.add_header("Authorization", "Bearer " + auth);
    }
    auto result = client.post("http://127.0.0.1:" +
                                  std::to_string(static_cast<int>(kPort)) +
                                  path,
                              body, coro_http::req_content_type::json);
    return HttpResult{result.net_err, result.status,
                      std::string(result.resp_body)};
  }

  void WaitReady() {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (std::chrono::steady_clock::now() < deadline) {
      if (Get("/health").status == 200) return;
      std::this_thread::sleep_for(20ms);
    }
    FAIL() << "server did not become ready";
  }

  static constexpr std::uint16_t kPort = 18091;

  std::unique_ptr<TokenizerPool> pool_;
  std::unique_ptr<ServerState> state_;
  std::unique_ptr<http::HttpServer> server_;
  std::thread serve_thread_;
  Status run_status_ = OkStatus();
};

TEST_F(HttpServerTest, HealthReportsOk) {
  auto result = Get("/health");
  ASSERT_FALSE(result.net_err) << result.net_err.message();
  EXPECT_EQ(result.status, 200);
  EXPECT_NE(result.body.find("\"ok\""), std::string::npos);
}

TEST_F(HttpServerTest, ModelsListsServedName) {
  auto result = Get("/v1/models");
  ASSERT_FALSE(result.net_err);
  EXPECT_EQ(result.status, 200);
  EXPECT_NE(result.body.find("test-model"), std::string::npos);
}

TEST_F(HttpServerTest, TokenizeEndToEnd) {
  auto result = Post("/v1/tokenize", R"({"text":"ab"})");
  ASSERT_FALSE(result.net_err);
  ASSERT_EQ(result.status, 200) << result.body;
  // FakeTokenizer: one id per byte → 2 tokens.
  EXPECT_NE(result.body.find(R"("count":2)"), std::string::npos)
      << result.body;
}

TEST_F(HttpServerTest, TokenizeRejectsMissingPayload) {
  auto result = Post("/v1/tokenize", R"({})");
  EXPECT_EQ(result.status, 400);
  EXPECT_NE(result.body.find("invalid_request_error"), std::string::npos);
}

TEST_F(HttpServerTest, DetokenizeEndToEnd) {
  // FakeTokenizer decodes id 97/98 to bytes 'a'/'b'.
  auto result = Post("/v1/detokenize", R"({"tokens":[97,98]})");
  ASSERT_FALSE(result.net_err);
  ASSERT_EQ(result.status, 200) << result.body;
  EXPECT_NE(result.body.find(R"("text":"ab")"), std::string::npos)
      << result.body;
}

TEST_F(HttpServerTest, CompletionWithoutEngineAnswers503) {
  auto result = Post("/v1/chat/completions",
                     R"({"messages":[{"role":"user","content":"hi"}]})");
  ASSERT_FALSE(result.net_err);
  EXPECT_EQ(result.status, 503);
  EXPECT_NE(result.body.find("engine not available"), std::string::npos);
}

TEST_F(HttpServerTest, BadJsonAnswers400) {
  auto result = Post("/v1/chat/completions", R"(not json)");
  EXPECT_EQ(result.status, 400);
}

TEST_F(HttpServerTest, BearerAuthRejectsAndAccepts) {
  // A second server with auth enabled on a different port.
  auto pool = TokenizerPool::CreateForTest(
      {std::make_shared<FakeTokenizer>()}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();
  ServerConfig config = TestConfig(kPort + 1);
  config.api.api_keys = {"secret-key"};
  ServerState state{config.max_inflight_requests};
  http::HandlerDeps deps;
  deps.tokenizers = pool->get();
  deps.engine = nullptr;
  deps.state = &state;
  deps.served_model_name = "test-model";
  deps.default_completion_max_tokens =
      config.default_completion_max_tokens;
  http::HttpServer authed(config, http::BuildRoutes(deps), state);
  std::thread serve([&] { authed.Run(); });

  const auto deadline = std::chrono::steady_clock::now() + 5s;
  coro_http_client probe;
  while (probe.get("http://127.0.0.1:18092/health").status != 200 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(20ms);
  }
  ASSERT_LT(std::chrono::steady_clock::now(), deadline)
      << "authed server did not become ready";

  const std::string base = "http://127.0.0.1:18092";
  coro_http_client no_key;
  EXPECT_EQ(no_key.get(base + "/v1/models").status, 401);

  coro_http_client wrong_key;
  wrong_key.add_header("Authorization", "Bearer wrong");
  EXPECT_EQ(wrong_key.post(base + "/v1/tokenize", R"({"text":"a"})",
                           coro_http::req_content_type::json)
                .status,
            401);

  coro_http_client good_key;
  good_key.add_header("Authorization", "Bearer secret-key");
  auto ok = good_key.post(base + "/v1/tokenize", R"({"text":"a"})",
                          coro_http::req_content_type::json);
  EXPECT_EQ(ok.status, 200);

  // /health stays open for probes.
  coro_http_client probe2;
  EXPECT_EQ(probe2.get(base + "/health").status, 200);

  authed.RequestShutdown();
  serve.join();
}

}  // namespace
}  // namespace inferx::server
