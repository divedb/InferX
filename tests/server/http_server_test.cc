#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include "asio.hpp"
#include "json/json.h"

#include "test_core.h"
#include "fake_tokenizer.h"
#include "session_test_support.h"
#include "inferx/sampling/sampling_params.h"
#include "server/http/http_server.h"
#include "server/http/routes.h"
#include "server/server_state.h"
#include "inferx/engine/engine.h"
#include "ylt/coro_http/coro_http_client.hpp"

// End-to-end tests over the real coro_http frontend: a HttpServer backed
// by a FakeTokenizer service and a CPU step executor (emits {97, 98} →
// "ab" then stops) — the full completion flow runs without a GPU. A
// separate engine-less server asserts the 404 semantics.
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
  std::string retry_after{};
};

Json::Value ParseJson(const std::string& body) {
  std::istringstream input(body);
  Json::Value value;
  std::string errors;
  EXPECT_TRUE(Json::parseFromStream(Json::CharReaderBuilder{}, input, &value,
                                    &errors)) << errors << body;
  return value;
}

ServerConfig TestConfig(std::uint16_t port) {
  ServerConfig config;
  config.api.host = "127.0.0.1";
  config.api.port = port;
  config.io_threads = 1;
  config.max_inflight_requests = 1;
  return config;
}

class HttpServerTest : public ::testing::Test {
 protected:
  virtual std::unique_ptr<EngineCore> MakeEngine() {
    return test::MakeCore();
  }

  virtual std::size_t QueueLimit() const { return 8; }
  virtual std::shared_ptr<FakeTokenizer> MakeTokenizer() {
    return std::make_shared<FakeTokenizer>();
  }

  void SetUp() override {
    auto service = TokenizerService::CreateForTest(
        MakeTokenizer(), QueueLimit());
    ASSERT_TRUE(service.ok()) << service.status();
    auto engine = Engine::CreateForTest(*service, MakeEngine());
    ASSERT_TRUE(engine.ok()) << engine.status();
    engine_ = std::move(*engine);
    ServerConfig config = TestConfig(kPort);
    config.drain_timeout = 1s;
    state_ = std::make_unique<ServerState>(config.max_inflight_requests);
    http::HandlerDeps deps{**service};
    deps.engine = engine_.get();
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
    server_->Shutdown();
    if (serve_thread_.joinable()) serve_thread_.join();
    EXPECT_TRUE(run_status_.ok()) << run_status_;
    server_.reset();
    engine_.reset();
    state_.reset();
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
    HttpResult copy{result.net_err, result.status, std::string(result.resp_body)};
    for (const auto& header : result.resp_headers) {
      if (header.name == "Retry-After") copy.retry_after = header.value;
    }
    return copy;
  }

  /// Base-URL variants for servers other than the fixture's.
  HttpResult GetFrom(const std::string& base, const std::string& path) {
    coro_http_client client;
    auto result = client.get(base + path);
    return HttpResult{result.net_err, result.status,
                      std::string(result.resp_body)};
  }

  HttpResult PostTo(const std::string& base, const std::string& path,
                    const std::string& body) {
    coro_http_client client;
    auto result = client.post(base + path, body,
                              coro_http::req_content_type::json);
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

  std::unique_ptr<Engine> engine_;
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

TEST_F(HttpServerTest, TextCompletionBufferedEndToEnd) {
  // FakeTokenizer encodes "ab" → {97, 98}; the CPU executor emits those
  // back; Decode → "ab" in the response.
  auto result = Post("/v1/completions", R"({"prompt":"ab"})");
  ASSERT_FALSE(result.net_err);
  ASSERT_EQ(result.status, 200) << result.body;
  const auto json = ParseJson(result.body);
  EXPECT_TRUE(json["id"].asString().starts_with("cmpl-"));
  EXPECT_GT(json["created"].asInt64(), 0);
  EXPECT_EQ(json["model"], "test-model");
  EXPECT_EQ(json["object"], "text_completion");
  ASSERT_EQ(json["choices"].size(), 1u);
  EXPECT_EQ(json["choices"][0]["text"], "ab");
  EXPECT_EQ(json["choices"][0]["finish_reason"], "stop");
  EXPECT_EQ(json["usage"]["prompt_tokens"].asInt(), 2);
  EXPECT_EQ(json["usage"]["completion_tokens"].asInt(), 2);
  EXPECT_EQ(json["usage"]["total_tokens"].asInt(), 4);
}

TEST_F(HttpServerTest, ChatCompletionBufferedEndToEnd) {
  // Chat renders the template (FakeTokenizer: "PROMPT[...]") then
  // encodes; the CPU executor's output is the response content.
  auto result = Post("/v1/chat/completions",
                     R"({"messages":[{"role":"user","content":"hi"}]})");
  ASSERT_FALSE(result.net_err);
  ASSERT_EQ(result.status, 200) << result.body;
  const auto json = ParseJson(result.body);
  EXPECT_TRUE(json["id"].asString().starts_with("chatcmpl-"));
  EXPECT_GT(json["created"].asInt64(), 0);
  EXPECT_EQ(json["model"], "test-model");
  EXPECT_EQ(json["object"], "chat.completion");
  ASSERT_EQ(json["choices"].size(), 1u);
  const auto& choice = json["choices"][0];
  EXPECT_EQ(choice["message"]["role"], "assistant");
  EXPECT_EQ(choice["message"]["content"], "ab");
  EXPECT_EQ(choice["finish_reason"], "stop");
  EXPECT_GT(json["usage"]["prompt_tokens"].asInt(), 0);
  EXPECT_EQ(json["usage"]["completion_tokens"].asInt(), 2);
}

TEST_F(HttpServerTest, StreamingFramesMatchCompletionProtocol) {
  for (bool chat : {false, true}) {
    SCOPED_TRACE(chat ? "chat" : "text");
    const auto result = chat
        ? Post("/v1/chat/completions",
               R"({"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}})")
        : Post("/v1/completions", R"({"prompt":"ab","stream":true})");
    ASSERT_FALSE(result.net_err);
    ASSERT_EQ(result.status, 200) << result.body;

    // Compare parsed frames so JSON key order and generated metadata can vary.
    std::istringstream frames(result.body);
    std::string line;
    std::string id;
    Json::Int64 created = 0;
    for (int i = 0; i < (chat ? 4 : 3); ++i) {
      ASSERT_TRUE(std::getline(frames, line));
      ASSERT_TRUE(line.starts_with("data: ")) << line;
      const auto frame = ParseJson(line.substr(6));
      if (i == 0) {
        id = frame["id"].asString();
        created = frame["created"].asInt64();
        EXPECT_TRUE(id.starts_with(chat ? "chatcmpl-" : "cmpl-"));
        EXPECT_GT(created, 0);
      }
      EXPECT_EQ(frame["id"].asString(), id);
      EXPECT_EQ(frame["created"].asInt64(), created);
      EXPECT_EQ(frame["model"].asString(), "test-model");
      EXPECT_EQ(frame["object"].asString(),
                chat ? "chat.completion.chunk" : "text_completion");
      if (i == 3) {
        const auto& usage = frame["usage"];
        EXPECT_EQ(usage["completion_tokens"].asInt(), 2);
        EXPECT_GT(usage["prompt_tokens"].asInt(), 0);
        EXPECT_EQ(usage["total_tokens"].asInt(),
                  usage["prompt_tokens"].asInt() + 2);
      } else {
        ASSERT_EQ(frame["choices"].size(), 1u);
        const auto& choice = frame["choices"][0];
        EXPECT_EQ(choice["index"].asUInt(), 0u);
        ASSERT_TRUE(choice.isMember("finish_reason"));
        if (i < 2) {
          EXPECT_TRUE(choice["finish_reason"].isNull());
          EXPECT_EQ(chat ? choice["delta"]["content"] : choice["text"], i == 0 ? "a" : "b");
        } else {
          EXPECT_EQ(choice["finish_reason"], "stop");
        }
      }
      ASSERT_TRUE(std::getline(frames, line));
      EXPECT_TRUE(line.empty());
    }
    ASSERT_TRUE(std::getline(frames, line));
    EXPECT_EQ(line, "data: [DONE]");
    ASSERT_TRUE(std::getline(frames, line));
    EXPECT_TRUE(line.empty());
    EXPECT_FALSE(std::getline(frames, line));
  }
}

TEST_F(HttpServerTest, InvalidSamplingAndOverloadFailBeforeSse) {
  {
    ServerState::Guard occupied(*state_, /*gated=*/true);
    ASSERT_TRUE(occupied.admitted());
    const auto invalid = Post("/v1/completions",
                              R"({"prompt":"ab","stream":true,"top_k":-1})");
    ASSERT_EQ(invalid.status, 400) << invalid.body;
    EXPECT_EQ(ParseJson(invalid.body)["error"]["type"], "invalid_request_error");

    const auto busy = Post("/v1/completions", R"({"prompt":"ab","stream":true})");
    ASSERT_EQ(busy.status, 503) << busy.body;
    EXPECT_EQ(ParseJson(busy.body)["error"]["type"], "server_error");
    EXPECT_EQ(busy.retry_after, "1");
    EXPECT_EQ(state_->inflight(), 1u);
  }
  EXPECT_EQ(Post("/v1/completions", R"({"prompt":"ab"})").status, 200);
}

TEST_F(HttpServerTest, DrainRejectsNewSessionsAndTokenizeAfterValidation) {
  state_->BeginDrain();
  EXPECT_EQ(Get("/health").status, 503);
  EXPECT_EQ(Post("/v1/embeddings", "{}").status, 400);
  EXPECT_EQ(Post("/v1/embeddings", R"({"input":"ab"})").status, 503);
  EXPECT_EQ(Post("/v1/chat/completions",
                 R"({"messages":[{"role":"user","content":"hi"}]})").status,
            503);
  EXPECT_EQ(Post("/v1/completions", R"({"prompt":"ab"})").status, 503);
  EXPECT_EQ(Post("/v1/tokenize", R"({"text":"ab"})").status, 503);
  EXPECT_EQ(Post("/v1/detokenize", R"({"tokens":[97]})").status, 503);
  EXPECT_EQ(state_->inflight(), 0u);
}

enum class EmbeddingResultCase { kVector, kEmpty, kError };

class EmbeddingHttpTest : public HttpServerTest,
                          public ::testing::WithParamInterface<EmbeddingResultCase> {
 protected:
  std::unique_ptr<EngineCore> MakeEngine() override {
    std::vector<float> vector;
    Status error = OkStatus();
    if (GetParam() == EmbeddingResultCase::kVector) vector = {0.25f, -0.5f};
    if (GetParam() == EmbeddingResultCase::kError) {
      error = absl::UnavailableError("backend unavailable");
    }
    return test::EmbeddingCore(std::move(vector), std::move(error));
  }
};

TEST_P(EmbeddingHttpTest, MatchesDirectEngineResult) {
  test::ManualPoster poster;
  auto stream = engine_->Embed({TextPrompt{"ab"}}, poster.poster());
  ASSERT_TRUE(poster.WaitReady(stream));
  auto direct = stream.Next().await_resume();
  ASSERT_TRUE(direct);
  ASSERT_TRUE(stream.finished());

  const auto response = Post("/v1/embeddings", R"({"input":"ab"})");
  auto json = ParseJson(response.body);
  if (GetParam() == EmbeddingResultCase::kVector) {
    ASSERT_TRUE(direct->error.ok());
    ASSERT_EQ(response.status, 200);
    EXPECT_EQ(json["model"], "test-model");
    EXPECT_EQ(json["usage"]["prompt_tokens"].asUInt(), direct->prompt_tokens);
    EXPECT_EQ(json["usage"]["total_tokens"].asUInt(), direct->prompt_tokens);
    const auto& vector = json["data"][0]["embedding"];
    ASSERT_EQ(vector.size(), direct->embedding.size());
    for (Json::ArrayIndex i = 0; i < vector.size(); ++i) {
      EXPECT_FLOAT_EQ(vector[i].asFloat(), direct->embedding[i]);
    }
  } else {
    const bool empty = GetParam() == EmbeddingResultCase::kEmpty;
    EXPECT_EQ(direct->error.code(), empty ? absl::StatusCode::kUnimplemented
                                         : absl::StatusCode::kUnavailable);
    EXPECT_EQ(response.status, empty ? 500 : 503);
    EXPECT_EQ(json["error"]["message"].asString(), direct->error.message());
    EXPECT_EQ(json["error"]["type"], "server_error");
  }
}

INSTANTIATE_TEST_SUITE_P(Backend, EmbeddingHttpTest,
                         ::testing::Values(EmbeddingResultCase::kVector,
                                           EmbeddingResultCase::kEmpty,
                                           EmbeddingResultCase::kError));

class FullEncodeQueueTest : public HttpServerTest {
  std::size_t QueueLimit() const override { return 0; }
};

TEST_F(FullEncodeQueueTest, EncodeFailureReleasesAdmission) {
  auto result = Post("/v1/completions", R"({"prompt":"ab","stream":true})");
  EXPECT_EQ(result.status, 503);
  EXPECT_NE(result.body.find("tokenizer queue full"), std::string::npos);
  EXPECT_EQ(state_->inflight(), 0u);
  EXPECT_EQ(Post("/v1/embeddings", R"({"input":"ab"})").status, 503);
  EXPECT_EQ(state_->inflight(), 0u);
}

// The first stream waits for the test to acknowledge cancellation. Later
// submissions complete normally so a broken admission gate cannot hang a test.
class HeldSessionTest : public HttpServerTest {
 protected:
  std::unique_ptr<EngineCore> MakeEngine() override {
    submitted_ = submitted_promise_.get_future();
    cancelled_ = cancelled_promise_.get_future();
    return test::ScriptedCore([this](EngineCommand& command) {
      if (auto* submit = std::get_if<SubmitCommand>(&command)) {
        if (submit->request.GetRequestId() == 1) {
          submitted_promise_.set_value(submit->producer);
        } else {
          StreamEvent done;
          done.terminal = true;
          submit->producer.Push(std::move(done));
        }
      } else if (auto* cancel = std::get_if<CancelCommand>(&command)) {
        if (cancel->id == 1) cancelled_promise_.set_value();
      }
    });
  }

  std::promise<RequestStreamProducer> submitted_promise_;
  std::promise<void> cancelled_promise_;
  std::future<RequestStreamProducer> submitted_;
  std::future<void> cancelled_;
};

class BlockedEncodeTest : public HttpServerTest {
 protected:
  std::shared_ptr<FakeTokenizer> MakeTokenizer() override { return tokenizer_; }
  std::shared_ptr<FakeTokenizer> tokenizer_ = std::make_shared<FakeTokenizer>();
};

TEST_F(BlockedEncodeTest, TokenizeSelectsOnePromptAndAppliesItsOptions) {
  EXPECT_EQ(Post("/v1/tokenize", R"({"text":"ab","messages":[]})").status, 400);
  ASSERT_EQ(Post("/v1/tokenize", R"({"text":"ab","add_special_tokens":false})").status,
            200);
  ASSERT_EQ(Post("/v1/tokenize", R"({"messages":[],"add_special_tokens":true})").status,
            200);
  auto& observed = tokenizer_->observations();
  std::lock_guard lock(observed.mu);
  EXPECT_EQ(observed.templates, std::vector<std::string>{"[]"});
  EXPECT_EQ(observed.add_special, (std::vector<bool>{false, false}));
}

TEST_F(BlockedEncodeTest, TimeoutKeepsExecutorAliveUntilEncodeResumes) {
  std::unique_lock block(tokenizer_->observations().mu);
  auto request = std::async(std::launch::async, [this] {
    return Post("/v1/completions", R"({"prompt":"ab"})");
  });
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!state_->inflight() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(state_->inflight(), 1u);
  std::promise<void> timed_out;
  std::stop_callback observe(state_->cancellation(), [&] { timed_out.set_value(); });
  server_->Shutdown();
  EXPECT_EQ(timed_out.get_future().wait_for(5s), std::future_status::ready);
  EXPECT_EQ(state_->inflight(), 1u);
  block.unlock();
  request.get();
  serve_thread_.join();
  EXPECT_EQ(state_->inflight(), 0u);
}

TEST_F(HeldSessionTest, TimeoutAbortsEmbeddingAndWaitsForTerminal) {
  auto request = std::async(std::launch::async, [this] {
    return Post("/v1/embeddings", R"({"input":"ab"})");
  });
  ASSERT_EQ(submitted_.wait_for(5s), std::future_status::ready);
  auto producer = submitted_.get();
  server_->Shutdown();
  EXPECT_EQ(cancelled_.wait_for(5s), std::future_status::ready);
  EXPECT_EQ(state_->inflight(), 1u);
  StreamEvent aborted;
  aborted.terminal = true;
  aborted.reason = FinishReason::kAborted;
  producer.Push(std::move(aborted));
  request.get();
  serve_thread_.join();
  EXPECT_EQ(state_->inflight(), 0u);
}

class SlowReaderTest : public HeldSessionTest {
 protected:
  std::shared_ptr<FakeTokenizer> MakeTokenizer() override {
    auto pieces = FakeTokenizer::DefaultPieces();
    pieces[1] = std::string(64 * 1024, 'x');
    return std::make_shared<FakeTokenizer>(std::move(pieces));
  }
};

TEST_F(SlowReaderTest, TimeoutInterruptsBlockedSseWrite) {
  asio::ip::tcp::iostream client;
  client.expires_after(5s);
  client.connect("127.0.0.1", std::to_string(kPort));
  client.socket().set_option(asio::socket_base::receive_buffer_size(1024));
  const std::string body = R"({"prompt":"ab","stream":true})";
  client << "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: "
         << body.size() << "\r\n\r\n" << body << std::flush;
  ASSERT_EQ(submitted_.wait_for(5s), std::future_status::ready);
  auto producer = submitted_.get();
  std::string line;
  std::getline(client, line);
  EXPECT_NE(line.find("200"), std::string::npos);
  // Keep the socket open without reading any frames. Fill its write buffer.
  for (int i = 0; i < 128; ++i) {
    StreamEvent batch;
    batch.tokens = {1};
    producer.Push(std::move(batch));
  }
  server_->Shutdown();
  EXPECT_EQ(cancelled_.wait_for(5s), std::future_status::ready);
  StreamEvent aborted;
  aborted.terminal = true;
  aborted.reason = FinishReason::kAborted;
  producer.Push(std::move(aborted));
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (state_->inflight() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(state_->inflight(), 0u);
  client.socket().close();
}

TEST_F(HeldSessionTest, DrainLetsAdmittedRequestFinish) {
  auto first = std::async(std::launch::async, [this] {
    return Post("/v1/completions", R"({"prompt":"ab"})");
  });
  ASSERT_EQ(submitted_.wait_for(5s), std::future_status::ready);
  auto producer = submitted_.get();
  EXPECT_EQ(state_->inflight(), 1u);
  state_->BeginDrain();
  EXPECT_EQ(Post("/v1/completions", R"({"prompt":"ab"})").status, 503);
  EXPECT_EQ(state_->inflight(), 1u);

  StreamEvent terminal;
  terminal.terminal = true;
  terminal.reason = FinishReason::kStopped;
  producer.Push(std::move(terminal));
  EXPECT_EQ(first.get().status, 200);
  EXPECT_EQ(state_->inflight(), 0u);
}

TEST_F(HeldSessionTest, DisconnectKeepsSlotUntilEngineTerminal) {
  asio::ip::tcp::iostream client;
  client.expires_after(5s);
  client.connect("127.0.0.1", std::to_string(kPort));
  const std::string body = R"({"prompt":"ab","stream":true})";
  client << "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
            "Content-Type: application/json\r\nContent-Length: "
         << body.size() << "\r\n\r\n" << body << std::flush;
  ASSERT_EQ(submitted_.wait_for(5s), std::future_status::ready);
  auto producer = submitted_.get();
  std::string line;
  std::getline(client, line);
  EXPECT_NE(line.find("200"), std::string::npos);
  EXPECT_EQ(state_->inflight(), 1u);
  EXPECT_EQ(Post("/v1/completions", R"({"prompt":"ab"})").status, 503);
  EXPECT_EQ(Post("/v1/embeddings", R"({"input":"ab"})").status, 503);
  EXPECT_EQ(Post("/v1/tokenize", R"({"text":"ab"})").status, 200);

  // Reset the connection after the SSE headers, before the first delta.
  client.socket().set_option(asio::socket_base::linger(true, 0));
  client.socket().close();
  // TCP can accept a write before the reset reaches the server. Keep
  // producing deltas as a real decode loop would, up to a bounded deadline.
  const auto cancel_deadline = std::chrono::steady_clock::now() + 5s;
  while (cancelled_.wait_for(5ms) != std::future_status::ready &&
         std::chrono::steady_clock::now() < cancel_deadline) {
    StreamEvent batch;
    batch.tokens = {97};
    producer.Push(std::move(batch));
  }
  EXPECT_EQ(cancelled_.wait_for(0s), std::future_status::ready);
  // A second HTTP round trip also lets the failed writer finish its turn.
  EXPECT_EQ(Post("/v1/completions", R"({"prompt":"ab"})").status, 503);
  EXPECT_EQ(state_->inflight(), 1u);

  StreamEvent aborted;
  aborted.terminal = true;
  aborted.reason = FinishReason::kAborted;
  producer.Push(std::move(aborted));
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (state_->inflight() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  EXPECT_EQ(state_->inflight(), 0u);
  EXPECT_EQ(Post("/v1/completions", R"({"prompt":"ab"})").status, 200);
  EXPECT_EQ(state_->inflight(), 0u);
}

TEST_F(HttpServerTest, CompletionWithoutEngineAnswers404) {
  // A server with no inference service: the completion/embedding routes
  // are not registered (decision F) while the rest keeps serving.
  auto service = TokenizerService::CreateForTest(
      std::make_shared<FakeTokenizer>(), 8);
  ASSERT_TRUE(service.ok()) << service.status();
  ServerConfig config = TestConfig(kPort + 2);
  ServerState state{config.max_inflight_requests};
  http::HandlerDeps deps{**service};
  deps.state = &state;
  deps.served_model_name = "test-model";
  deps.default_completion_max_tokens =
      config.default_completion_max_tokens;
  http::HttpServer bare(config, http::BuildRoutes(deps), state);
  std::thread serve([&] { bare.Run(); });

  const auto deadline = std::chrono::steady_clock::now() + 5s;
  coro_http_client probe;
  const std::string base = "http://127.0.0.1:18093";
  while (probe.get(base + "/health").status != 200 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(20ms);
  }
  ASSERT_LT(std::chrono::steady_clock::now(), deadline)
      << "bare server did not become ready";

  EXPECT_EQ(PostTo(base, "/v1/completions", R"({"prompt":"ab"})").status,
            404);
  EXPECT_EQ(
      PostTo(base, "/v1/chat/completions",
             R"({"messages":[{"role":"user","content":"hi"}]})")
          .status,
      404);
  EXPECT_EQ(PostTo(base, "/v1/embeddings", R"({"input":"ab"})").status, 404);

  // Non-inference routes are unaffected.
  EXPECT_EQ(GetFrom(base, "/v1/models").status, 200);
  EXPECT_EQ(PostTo(base, "/v1/tokenize", R"({"text":"ab"})").status, 200);

  EXPECT_EQ(PostTo(base, "/v1/detokenize", R"({"tokens":[97,98]})").status,
            200);

  bare.Shutdown();
  serve.join();
}

TEST_F(HttpServerTest, BadJsonAnswers400) {
  auto result = Post("/v1/chat/completions", R"(not json)");
  EXPECT_EQ(result.status, 400);
}

TEST_F(HttpServerTest, BearerAuthRejectsAndAccepts) {
  // A second server with auth enabled on a different port.
  auto service = TokenizerService::CreateForTest(
      std::make_shared<FakeTokenizer>(), 8);
  ASSERT_TRUE(service.ok()) << service.status();
  ServerConfig config = TestConfig(kPort + 1);
  config.api.api_keys = {"secret-key"};
  ServerState state{config.max_inflight_requests};
  http::HandlerDeps deps{**service};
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

  authed.Shutdown();
  serve.join();
}

}  // namespace
}  // namespace inferx::server
