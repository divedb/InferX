#include <gtest/gtest.h>

#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/model_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/sampling/sampling_params.h"
#include "server/engine_core.h"
#include "server/request_session.h"
#include "server/server_context.h"
#include "server/tokenizer_pool.h"

namespace inferx::server {
namespace {

/// A session harness without a Drogon loop: the test thread polls for
/// events and acts as the pinned loop (non-streaming requests deliver
/// everything through one terminal event).
class PollingHarness {
 public:
  std::shared_ptr<RequestSession> session;

  explicit PollingHarness(std::shared_ptr<Tokenizer> tokenizer,
                          RequestId id) {
    session = RequestSession::Create(
        SessionKind::kChat, /*streaming=*/false, id, /*stops=*/{},
        /*pending_bound=*/4096, /*byte_bound=*/1 << 20,
        /*max_write_batch=*/4096, std::move(tokenizer));
    session->SetDispatcher([weak = session->weak_from_this()] {
      if (auto locked = weak.lock()) locked->Drain();
    });
  }

  /// Waits (bounded) for the session to reach its terminal state, acting
  /// as the pinned loop between polls.
  bool WaitFinished(std::chrono::seconds timeout = std::chrono::seconds{
      120}) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      session->Drain();  // No-op without pending events.
      if (session->finished()) return true;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return session->finished();
  }
};

class EngineCoreTest : public ::testing::Test {
 protected:
  ServerContext context;
  std::unique_ptr<EngineCore> engine;
  std::shared_ptr<TokenizerPool> tokenizers;

  void SetUp() override {
    ModelConfig model;
    model.model_dir = "models/Qwen3-0.6B";
    ASSERT_TRUE(model.device.Validate().ok());

    auto pool = TokenizerPool::Create(model, /*prompt_workers=*/1,
                                      /*queue_limit=*/4, /*decode=*/1);
    ASSERT_TRUE(pool.ok()) << pool.status();
    tokenizers = std::move(*pool);

    auto core = EngineCore::Create(model, CacheConfig{}, SchedulerConfig{},
                                   ExecutionConfig{}, ParallelConfig{},
                                   &context);
    ASSERT_TRUE(core.ok()) << core.status();
    engine = std::move(*core);
    context.engine = engine.get();
  }

  void TearDown() override {
    if (engine != nullptr) {
      engine->RequestStop();
      engine->WaitStopped();
    }
  }
};

TEST_F(EngineCoreTest, RunsRequestToTerminal) {
  const RequestId id = engine->AllocateId();
  PollingHarness harness(tokenizers->DecodeTokenizer(0), id);
  harness.session->SetAbortHook(
      [this](RequestId request_id) { engine->Abort(request_id); });

  sampling::SamplingParams params;
  params.max_tokens = 8;
  params.temperature = 0.0f;  // Greedy.
  // Short fixed prompt; ids come from the real tokenizer's vocabulary.
  auto prompt = tokenizers->DecodeTokenizer(0)->Encode("1 2 3");
  ASSERT_TRUE(prompt.ok()) << prompt.status();

  engine->Submit(EngineSubmission{
      Request(id, *prompt, params, RequestSession::MonotonicSeconds()),
      harness.session});

  ASSERT_TRUE(harness.WaitFinished());
  RequestSession::FinishAwaiter awaiter(*harness.session);
  const SessionTerminal terminal = awaiter.await_resume();
  EXPECT_TRUE(terminal.error.ok()) << terminal.error;
  EXPECT_TRUE(terminal.reason == FinishReason::kStopped ||
              terminal.reason == FinishReason::kLengthCapped);
  EXPECT_GT(terminal.completion_tokens, 0u);
  EXPECT_EQ(terminal.prompt_tokens,
            static_cast<std::uint32_t>(prompt->size()));
  EXPECT_FALSE(terminal.text.empty());
}

TEST_F(EngineCoreTest, AbortsOutstandingRequest) {
  const RequestId id = engine->AllocateId();
  PollingHarness harness(tokenizers->DecodeTokenizer(0), id);
  harness.session->SetAbortHook(
      [this](RequestId request_id) { engine->Abort(request_id); });

  sampling::SamplingParams params;
  params.max_tokens = 64;
  params.temperature = 0.0f;
  auto prompt = tokenizers->DecodeTokenizer(0)->Encode(
      "Write a very long story about a robot.");
  ASSERT_TRUE(prompt.ok()) << prompt.status();

  engine->Submit(EngineSubmission{
      Request(id, *prompt, params, RequestSession::MonotonicSeconds()),
      harness.session});

  engine->Abort(id);  // Unknown-yet or running: either way it aborts.
  ASSERT_TRUE(harness.WaitFinished());
  RequestSession::FinishAwaiter awaiter(*harness.session);
  const SessionTerminal terminal = awaiter.await_resume();
  EXPECT_EQ(terminal.reason, FinishReason::kAborted);
}

TEST_F(EngineCoreTest, StatsReflectEngine) {
  const SchedulerStats stats = engine->Stats();
  EXPECT_GE(stats.num_running, 0);
  EXPECT_GE(stats.num_waiting, 0);
}

}  // namespace
}  // namespace inferx::server
