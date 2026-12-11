#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "fake_engine.h"
#include "fake_tokenizer.h"
#include "inferx/engine/engine_core.h"
#include "server/completion_service.h"
#include "server/server_state.h"
#include "server/serving_types.h"
#include "server/tokenizer_pool.h"

// Unit tests for CompletionService — the serving core — over a
// FakeTokenizer pool and fake engines, with no HTTP and no GPU: the
// session's event sequence (started → deltas → terminal with usage, or
// the mapped failure) is asserted directly (docs/server_design.md §5.5).
namespace inferx::server {
namespace {

using namespace std::chrono_literals;

/// \brief Thread-safe manual TaskPoster: posts are queued and executed
///        by the test thread's Drain(), so coroutine resumption order
///        is observable and deterministic-ish.
class ManualPoster {
 public:
  TaskPoster poster() {
    TaskPoster p;
    auto enqueue = [this](std::function<void()> fn) {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push_back(std::move(fn));
    };
    p.post = enqueue;
    p.post_after = [enqueue](std::function<void()> fn, double) {
      // Timeouts are not exercised here; run immediately.
      enqueue(std::move(fn));
    };
    return p;
  }

  void Drain() {
    std::deque<std::function<void()>> batch;
    {
      std::lock_guard<std::mutex> lock(mu_);
      batch.swap(queue_);
    }
    for (auto& fn : batch) fn();
  }

 private:
  std::mutex mu_;
  std::deque<std::function<void()>> queue_;
};

/// Everything the test observes from one session.
struct SessionOutcome {
  bool got_started = false;
  RequestId request_id = 0;
  std::int64_t created = 0;
  std::string text;
  CompletionEvent terminal;
  bool saw_terminal = false;
};

async_simple::coro::Lazy<void> ConsumeSession(CompletionService& service,
                                              CompletionRequest request,
                                              TaskPoster poster,
                                              SessionOutcome* out) {
  CompletionStream stream = service.StartSession(std::move(request), poster);
  while (auto event = co_await stream.Next()) {
    switch (event->kind) {
      case CompletionEvent::Kind::kStarted:
        out->got_started = true;
        out->request_id = event->request_id;
        out->created = event->created;
        break;
      case CompletionEvent::Kind::kTextDelta:
        out->text.append(event->text_delta);
        break;
      case CompletionEvent::Kind::kTerminal:
        out->terminal = std::move(*event);
        out->saw_terminal = true;
        break;
    }
  }
}

/// Drives one session to completion through the manual poster and
/// returns the outcome.
SessionOutcome RunSession(CompletionService& service, CompletionRequest request,
                          ManualPoster* poster) {
  SessionOutcome outcome;
  std::atomic<bool> done{false};
  auto consumer = ConsumeSession(service, std::move(request), poster->poster(),
                                 &outcome);
  std::move(consumer).start(
      [&done](async_simple::Try<void>) { done = true; });

  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!done.load() && std::chrono::steady_clock::now() < deadline) {
    poster->Drain();
    std::this_thread::sleep_for(1ms);
  }
  poster->Drain();  // Trailing posts (stream dtor auto-cancel, etc.).
  EXPECT_TRUE(done.load()) << "session did not complete";
  return outcome;
}

std::unique_ptr<TokenizerPool> FakePool(std::size_t queue_limit = 8) {
  auto pool = TokenizerPool::CreateForTest(
      {std::make_shared<FakeTokenizer>()}, queue_limit);
  return pool.ok() ? std::move(*pool) : nullptr;
}

CompletionRequest PlainPrompt(std::string prompt) {
  CompletionRequest request;
  request.prompt = std::move(prompt);
  return request;
}

TEST(CompletionServiceTest, HappyPathDeliversStartedDeltaTerminal) {
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  FakeInferenceService engine{{97, 98}};  // "ab" through FakeTokenizer.
  ServerState state{1000};
  CompletionService service{
      {&state, pool.get(), &engine, pool->vocab_info()}};
  ManualPoster poster;

  SessionOutcome outcome = RunSession(service, PlainPrompt("ab"), &poster);

  EXPECT_TRUE(outcome.got_started);
  EXPECT_GT(outcome.request_id, RequestId{0});
  EXPECT_GT(outcome.created, 0);
  EXPECT_EQ(outcome.text, "ab");
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.kind, CompletionEvent::Kind::kTerminal);
  EXPECT_EQ(outcome.terminal.reason, FinishReason::kStopped);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kNone);
  EXPECT_TRUE(outcome.terminal.error.ok());
  EXPECT_EQ(outcome.terminal.prompt_tokens, 2u);
  EXPECT_EQ(outcome.terminal.completion_tokens, 2u);
}

TEST(CompletionServiceTest, AdmissionFailureIsTheFirstEvent) {
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  FakeInferenceService engine{{97, 98}};
  ServerState state{0};  // No capacity.
  CompletionService service{
      {&state, pool.get(), &engine, pool->vocab_info()}};
  ManualPoster poster;

  SessionOutcome outcome = RunSession(service, PlainPrompt("ab"), &poster);

  EXPECT_FALSE(outcome.got_started);
  EXPECT_TRUE(outcome.text.empty());
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kAdmission);
  EXPECT_EQ(outcome.terminal.error.code(),
            absl::StatusCode::kResourceExhausted);
}

TEST(CompletionServiceTest, EngineFailureSurfacesAsTerminal) {
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  auto engine = EngineCore::CreateForTest();  // Fails every submission.
  ServerState state{1000};
  CompletionService service{
      {&state, pool.get(), engine.get(), pool->vocab_info()}};
  ManualPoster poster;

  SessionOutcome outcome = RunSession(service, PlainPrompt("ab"), &poster);

  EXPECT_TRUE(outcome.got_started);  // Submit succeeded (stub stream).
  EXPECT_TRUE(outcome.text.empty());
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(outcome.terminal.error.code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(outcome.terminal.prompt_tokens, 2u);
}

TEST(CompletionServiceTest, ContextLengthExceededSurfacesAsTerminal) {
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  FakeInferenceService engine{{97, 98}};
  ServerState state{1000};
  // FakeTokenizer reports model_max_len 8192; ask for more.
  VocabInfo vocab = pool->vocab_info();
  vocab.model_max_len = 4;
  CompletionService service{{&state, pool.get(), &engine, vocab}};
  ManualPoster poster;

  CompletionRequest request = PlainPrompt("ab");
  request.sampling.max_tokens = 8;  // 2 + 8 > 4.
  SessionOutcome outcome = RunSession(service, std::move(request), &poster);

  EXPECT_FALSE(outcome.got_started);
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kContextLength);
  EXPECT_EQ(outcome.terminal.error.code(),
            absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace inferx::server
