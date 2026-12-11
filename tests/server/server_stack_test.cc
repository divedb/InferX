#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "fake_tokenizer.h"
#include "inferx/engine/engine_core.h"
#include "server/server_stack.h"
#include "server/tokenizer_pool.h"
#include "ylt/coro_http/coro_http_client.hpp"

// Assembly-level tests over ServerStack: component construction order,
// the engine failure hook → frontend drain wiring, and graceful
// teardown (docs/server_design.md §10, §13 Step 4).
namespace inferx::server {
namespace {

using namespace std::chrono_literals;

using coro_http::coro_http_client;

constexpr std::uint16_t kPort = 18095;

ServeConfig TestConfig(std::uint16_t port) {
  ServeConfig config;
  config.server.api.host = "127.0.0.1";
  config.server.api.port = port;
  config.server.io_threads = 1;
  config.model.served_model_name = "test-model";
  return config;
}

std::unique_ptr<TokenizerPool> FakePool() {
  auto pool = TokenizerPool::CreateForTest(
      {std::make_shared<FakeTokenizer>()}, /*queue_limit=*/8);
  if (!pool.ok()) return nullptr;
  return std::move(*pool);
}

void WaitReady(const std::string& base) {
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (std::chrono::steady_clock::now() < deadline) {
    coro_http_client client;
    if (client.get(base + "/health").status == 200) return;
    std::this_thread::sleep_for(20ms);
  }
  FAIL() << "server did not become ready";
}

TEST(ServerStackTest, ServesWithoutEngineAndStopsGracefully) {
  const std::string base = "http://127.0.0.1:" +
                           std::to_string(static_cast<int>(kPort));
  auto stack = ServerStack::CreateForTest(TestConfig(kPort), FakePool(),
                                          /*engine=*/nullptr);
  ASSERT_TRUE(stack.ok()) << stack.status();

  Status run_status = OkStatus();
  std::thread serve([&] { run_status = (*stack)->Run(); });
  ASSERT_NO_FATAL_FAILURE(WaitReady(base));

  // No engine: completion routes unregistered (404)…
  coro_http_client completion;
  EXPECT_EQ(completion.post(base + "/v1/completions", R"({"prompt":"ab"})",
                            coro_http::req_content_type::json)
                .status,
            404);
  // …while the tokenize path serves through the injected pool.
  coro_http_client tokenize;
  EXPECT_EQ(tokenize.post(base + "/v1/tokenize", R"({"text":"ab"})",
                          coro_http::req_content_type::json)
                .status,
            200);

  (*stack)->RequestShutdown();
  serve.join();
  EXPECT_TRUE(run_status.ok()) << run_status;
}

TEST(ServerStackTest, EngineFailureHookDrainsTheFrontend) {
  const std::string base = "http://127.0.0.1:" +
                           std::to_string(static_cast<int>(kPort + 1));
  auto engine = EngineCore::CreateForTest();
  EngineCore* engine_raw = engine.get();  // The stack owns the engine.
  auto stack = ServerStack::CreateForTest(TestConfig(kPort + 1), FakePool(),
                                          std::move(engine));
  ASSERT_TRUE(stack.ok()) << stack.status();

  Status run_status = OkStatus();
  std::thread serve([&] { run_status = (*stack)->Run(); });
  ASSERT_NO_FATAL_FAILURE(WaitReady(base));

  // With the (stub) engine the completion routes are registered; the
  // stub fails every submission with kError → 500 through the full
  // handler flow.
  coro_http_client completion;
  auto failed = completion.post(base + "/v1/completions",
                                R"({"prompt":"ab"})",
                                coro_http::req_content_type::json);
  EXPECT_EQ(failed.status, 500);

  // Fire the engine failure hook the way the engine thread will: the
  // frontend drains and Run() returns.
  engine_raw->FireFailureHookForTest(
      absl::InternalError("simulated engine failure"));
  serve.join();
  EXPECT_TRUE(run_status.ok()) << run_status;
}

}  // namespace
}  // namespace inferx::server
