#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "asio.hpp"

#include "fake_tokenizer.h"
#include "inferx/engine/engine.h"
#include "inferx/engine/engine_core.h"
#include "server/serve_app.h"
#include "inferx/tokenizer/tokenizer_pool.h"
#include "ylt/coro_http/coro_http_client.hpp"

// Assembly-level tests over ServeApp: component construction order,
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

std::unique_ptr<Engine> FakeEngine(std::unique_ptr<EngineCore> core = nullptr) {
  return Engine::CreateForTest(FakePool(), std::move(core)).value();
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

TEST(ServeAppTest, FailedAssemblyReleasesInjectedComponents) {
  auto tokenizer = std::make_shared<FakeTokenizer>();
  std::weak_ptr<Tokenizer> lifetime = tokenizer;
  auto pool = TokenizerPool::CreateForTest({std::move(tokenizer)}, 8);
  ASSERT_TRUE(pool.ok());
  auto engine = Engine::CreateForTest(std::move(*pool), EngineCore::CreateForTest());
  ASSERT_TRUE(engine.ok());
  auto config = TestConfig(kPort);
  config.server.io_threads = 0;
  auto app = ServeApp::CreateForTest(config, std::move(*engine));
  EXPECT_FALSE(app.ok());
  EXPECT_TRUE(lifetime.expired());
}

#ifdef INFERX_TEST_TOKENIZER_DIR
TEST(ServeAppTest, BackendFailureUnwindsRealTokenizerWorkers) {
  auto config = TestConfig(kPort);
  config.model.tokenizer_dir = INFERX_TEST_TOKENIZER_DIR;
  config.model.device.device = "cpu";
  config.parallel.tensor_parallel_size = 2;
  config.server.tokenizer_workers = 2;
  auto app = ServeApp::Create(config);
  ASSERT_FALSE(app.ok());
  EXPECT_EQ(app.status().message(), "multi-GPU tensor parallelism requires CUDA");
}
#endif

TEST(ServeAppTest, ListenFailureStopsWorkersAndReturnsError) {
  asio::io_context context;
  asio::ip::tcp::acceptor occupied(
      context, {asio::ip::address_v4::loopback(), 0});
  auto pool = FakePool();
  auto* workers = pool.get();
  auto engine = Engine::CreateForTest(std::move(pool), EngineCore::CreateForTest());
  ASSERT_TRUE(engine.ok());
  auto app = ServeApp::CreateForTest(TestConfig(occupied.local_endpoint().port()),
                                     std::move(*engine));
  ASSERT_TRUE(app.ok());
  EXPECT_FALSE((*app)->Run().ok());
  EXPECT_EQ(workers->Submit({}).code(), absl::StatusCode::kFailedPrecondition);
  (*app)->RequestShutdown();
}

TEST(ServeAppTest, ShutdownBeforeRunDoesNotStartListening) {
  auto app = ServeApp::CreateForTest(TestConfig(kPort), FakeEngine());
  ASSERT_TRUE(app.ok());
  (*app)->RequestShutdown();
  EXPECT_TRUE((*app)->Run().ok());
}

TEST(ServeAppTest, ConcurrentShutdownAllowsRestartOnSamePort) {
  for (int attempt = 0; attempt < 2; ++attempt) {
    auto app = ServeApp::CreateForTest(TestConfig(kPort), FakeEngine());
    ASSERT_TRUE(app.ok());
    Status status;
    std::thread run([&] { status = (*app)->Run(); });
    WaitReady("http://127.0.0.1:" + std::to_string(kPort));
    std::vector<std::thread> callers;
    for (int i = 0; i < 8; ++i) {
      callers.emplace_back([&] { (*app)->RequestShutdown(); });
    }
    for (auto& caller : callers) caller.join();
    run.join();
    EXPECT_TRUE(status.ok()) << status;
  }
}

TEST(ServeAppTest, ServesWithoutEngineAndStopsGracefully) {
  const std::string base = "http://127.0.0.1:" +
                           std::to_string(static_cast<int>(kPort));
  auto app = ServeApp::CreateForTest(TestConfig(kPort), FakeEngine());
  ASSERT_TRUE(app.ok()) << app.status();

  Status run_status = OkStatus();
  std::thread serve([&] { run_status = (*app)->Run(); });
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

  (*app)->RequestShutdown();
  serve.join();
  EXPECT_TRUE(run_status.ok()) << run_status;
}

TEST(ServeAppTest, EngineFailureHookDrainsTheFrontend) {
  const std::string base = "http://127.0.0.1:" +
                           std::to_string(static_cast<int>(kPort + 1));
  auto engine = EngineCore::CreateForTest();
  EngineCore* engine_raw = engine.get();  // The app owns the engine.
  auto app = ServeApp::CreateForTest(TestConfig(kPort + 1),
                                     FakeEngine(std::move(engine)));
  ASSERT_TRUE(app.ok()) << app.status();

  Status run_status = OkStatus();
  std::thread serve([&] { run_status = (*app)->Run(); });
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
