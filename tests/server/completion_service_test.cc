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

#include "async_simple/coro/Lazy.h"
#include "fake_engine.h"
#include "fake_tokenizer.h"
#include "inferx/engine/engine_core.h"
#include "server/completion_service.h"
#include "server/embedding_service.h"
#include "inferx/tokenizer/tokenizer_pool.h"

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
      ready_.notify_one();
    };
    p.post = enqueue;
    p.post_after = [enqueue](std::function<void()> fn, double) {
      // Timeouts are not exercised here; run immediately.
      enqueue(std::move(fn));
    };
    return p;
  }

  // Hold the completed encode until the test explicitly resumes the session.
  bool WaitForPost() {
    std::unique_lock lock(mu_);
    return ready_.wait_for(lock, 5s, [this] { return !queue_.empty(); });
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
  std::condition_variable ready_;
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
                                              GenerationInput request,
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
SessionOutcome RunSession(CompletionService& service, GenerationInput request,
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

std::shared_ptr<TokenizerPool> FakePool(std::size_t queue_limit = 8) {
  auto pool = TokenizerPool::CreateForTest(
      {std::make_shared<FakeTokenizer>()}, queue_limit);
  return pool.ok() ? std::move(*pool) : nullptr;
}

GenerationInput PlainPrompt(std::string prompt) {
  GenerationInput request;
  request.prompt = std::move(prompt);
  return request;
}

// Single-session fake. The manual poster serializes Submit and delivery on
// the test thread. Cancellation and the engine's terminal are separate steps.
class PausedEngine final : public InferenceService {
 public:
  RequestId AllocateId() override { return 1; }

  StatusOr<RequestStream> Submit(Request request,
                                 TaskPoster poster) override {
    submitted = request.GetRequestId();
    if (on_submit) on_submit();
    producer = RequestStreamProducer(std::move(poster));
    producer.SetAbortHook([flag = cancelled] { *flag = true; });
    return producer.MakeStream();
  }

  void Cancel(RequestId id) override {
    if (id == submitted) *cancelled = true;
  }

  std::function<void()> on_submit;
  RequestId submitted = 0;
  std::shared_ptr<std::atomic<bool>> cancelled =
      std::make_shared<std::atomic<bool>>(false);
  RequestStreamProducer producer;
};

TEST(CompletionServiceTest, DecoderFailureCancelsBeforeStarted) {
  ManualPoster poster;
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  auto engine = std::make_shared<PausedEngine>();
  CompletionService service{{pool, engine, pool->vocab_info()}};
  // Shut down after encoding, just before lazy decoder initialization.
  engine->on_submit = [&] { pool->RequestStop(); };
  auto outcome = RunSession(service, PlainPrompt("ab"), &poster);
  EXPECT_TRUE(engine->cancelled->load());
  EXPECT_FALSE(outcome.got_started);
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(outcome.terminal.error.code(), absl::StatusCode::kFailedPrecondition);
}

TEST(CompletionServiceTest, CancellationBeforeEncodeResumesSkipsSubmission) {
  ManualPoster poster;
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  auto engine = std::make_shared<PausedEngine>();
  CompletionService service{{pool, engine, pool->vocab_info()}};
  auto stream = service.StartSession(PlainPrompt("ab"), poster.poster());
  ASSERT_TRUE(poster.WaitForPost());
  stream.Cancel();
  poster.Drain();

  EXPECT_EQ(engine->submitted, 0u);
  ASSERT_TRUE(stream.Next().await_ready());
  auto terminal = stream.Next().await_resume();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
  EXPECT_EQ(terminal->reason, FinishReason::kAborted);
  EXPECT_TRUE(stream.finished());
}

TEST(CompletionServiceTest, CancellationDuringSubmitOrAfterFirstBatch) {
  for (bool during_submit : {true, false}) {
    SCOPED_TRACE(during_submit ? "inside Submit" : "after first batch");
    ManualPoster poster;
    auto pool = FakePool();
    ASSERT_NE(pool, nullptr);
    auto engine = std::make_shared<PausedEngine>();
    CompletionService service{{pool, engine, pool->vocab_info()}};
    auto stream = service.StartSession(PlainPrompt("ab"), poster.poster());
    if (during_submit) engine->on_submit = [&] { stream.Cancel(); };
    ASSERT_TRUE(poster.WaitForPost());
    poster.Drain();

    ASSERT_EQ(engine->submitted, 1u);
    ASSERT_TRUE(stream.Next().await_ready());
    auto started = stream.Next().await_resume();
    ASSERT_TRUE(started);
    EXPECT_EQ(started->kind, CompletionEvent::Kind::kStarted);
    EXPECT_EQ(engine->cancelled->load(), during_submit);
    EXPECT_FALSE(stream.Next().await_ready());

    if (!during_submit) {
      StreamEvent batch;
      batch.tokens = {97, 98};
      engine->producer.Push(std::move(batch));
      poster.Drain();
      ASSERT_TRUE(stream.Next().await_ready());
      auto delta = stream.Next().await_resume();
      ASSERT_TRUE(delta);
      EXPECT_EQ(delta->kind, CompletionEvent::Kind::kTextDelta);
      EXPECT_EQ(delta->text_delta, "ab");
      stream.Cancel();
    }
    EXPECT_TRUE(engine->cancelled->load());
    EXPECT_FALSE(stream.Next().await_ready());

    StreamEvent aborted;
    aborted.terminal = true;
    aborted.reason = FinishReason::kAborted;
    aborted.num_prompt_tokens = 2;
    engine->producer.Push(std::move(aborted));
    poster.Drain();
    ASSERT_TRUE(stream.Next().await_ready());
    auto terminal = stream.Next().await_resume();
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
    EXPECT_EQ(terminal->reason, FinishReason::kAborted);
    EXPECT_EQ(terminal->completion_tokens, during_submit ? 0u : 2u);
    EXPECT_TRUE(stream.finished());
  }
}

TEST(EmbeddingServiceTest, CancelBeforeAndDuringSubmission) {
  for (bool early : {true, false}) {
    SCOPED_TRACE(early ? "before encode resumes" : "inside Submit");
    ManualPoster poster;
    auto pool = FakePool();
    ASSERT_NE(pool, nullptr);
    auto engine = std::make_shared<PausedEngine>();
    EmbeddingService service{{pool, engine, pool->vocab_info()}};
    auto stream = service.StartSession(EmbeddingInput{"ab"}, poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    if (early) {
      stream.Cancel();
    } else {
      engine->on_submit = [&] { stream.Cancel(); };
    }
    poster.Drain();
    EXPECT_EQ(engine->submitted, early ? 0u : 1u);
    if (!early) {
      EXPECT_TRUE(engine->cancelled->load());
      StreamEvent aborted;
      aborted.terminal = true;
      aborted.reason = FinishReason::kAborted;
      engine->producer.Push(std::move(aborted));
      poster.Drain();
    }
    ASSERT_TRUE(stream.Next().await_ready());
    auto terminal = stream.Next().await_resume();
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->error.code(), absl::StatusCode::kCancelled);
    EXPECT_TRUE(stream.finished());
  }
}

TEST(CompletionServiceTest, HappyPathDeliversStartedDeltaTerminal) {
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  auto engine = std::make_shared<FakeInferenceService>(
      std::vector<TokenId>{97, 98});
  CompletionService service{{pool, engine, pool->vocab_info()}};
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

TEST(CompletionServiceTest, FullEncodeQueueFailsBeforeSubmission) {
  auto pool = FakePool(/*queue_limit=*/0);
  ASSERT_NE(pool, nullptr);
  auto engine = std::make_shared<PausedEngine>();
  CompletionService service{{pool, engine, pool->vocab_info()}};
  ManualPoster poster;

  auto outcome = RunSession(service, PlainPrompt("ab"), &poster);
  EXPECT_FALSE(outcome.got_started);
  EXPECT_EQ(engine->submitted, 0u);
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(outcome.terminal.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(CompletionServiceTest, EngineFailureSurfacesAsTerminal) {
  auto pool = FakePool();
  ASSERT_NE(pool, nullptr);
  auto engine = EngineCore::CreateForTest();  // Fails every submission.
  CompletionService service{{pool, std::move(engine), pool->vocab_info()}};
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
  auto engine = std::make_shared<FakeInferenceService>(
      std::vector<TokenId>{97, 98});
  // FakeTokenizer reports model_max_len 8192; ask for more.
  VocabInfo vocab = pool->vocab_info();
  vocab.model_max_len = 4;
  CompletionService service{{pool, engine, vocab}};
  ManualPoster poster;

  GenerationInput request = PlainPrompt("ab");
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
