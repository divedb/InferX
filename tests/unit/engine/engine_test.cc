#include "inferx/engine/engine.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <coroutine>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include "fake_tokenizer.h"
#include "session_test_support.h"
#include "engine/session_resources.h"
#include "inferx/engine/engine_core.h"

namespace inferx {
namespace {

TEST(EngineTest, InvalidAssemblyFailsBeforeModelLoad) {
  EXPECT_FALSE(Engine::CreateForTest(nullptr, nullptr).ok());
  EXPECT_FALSE(Engine::Create({}, {}, {}, {}, {}, 0, 1).ok());
  EXPECT_FALSE(Engine::Create({}, {}, {}, {}, {}, 1, 0).ok());
}

TEST(EngineTest, TokenizerOnlyDrainsAcceptedWorkAndRejectsNewJobs) {
  auto tokenizer = std::make_shared<FakeTokenizer>();
  tokenizer->SetEos(3);
  auto pool = TokenizerPool::CreateForTest({tokenizer}, 8);
  ASSERT_TRUE(pool.ok());
  auto created = Engine::CreateForTest(std::move(*pool), nullptr);
  ASSERT_TRUE(created.ok()) << created.status();
  auto engine = std::move(*created);
  EXPECT_FALSE(engine->HasInference());
  EXPECT_EQ(engine->vocab_info().eos_token_id, 3);
  EXPECT_EQ(engine->vocab_info().model_max_len, 8192);

  std::promise<std::function<void()>> ready;
  TaskPoster poster;
  poster.post = [&](auto resume) { ready.set_value(std::move(resume)); };
  EncodeJob job;
  job.text = "ab";
  auto pending = engine->EncodeAsync(std::move(job), poster);
  ASSERT_TRUE(pending.await_suspend(std::noop_coroutine()));
  auto resume = ready.get_future().get();
  resume();
  auto ids = pending.await_resume();
  ASSERT_TRUE(ids.ok());
  EXPECT_EQ(*ids, (std::vector<TokenId>{97, 98}));
  auto text = engine->Decode(*ids);
  ASSERT_TRUE(text.ok());
  EXPECT_EQ(*text, "ab");

  EncodeJob queued;
  queued.text = "ab";
  TaskPoster inline_poster;
  inline_poster.post = [](auto resume) { resume(); };
  auto accepted = engine->EncodeAsync(std::move(queued), inline_poster);
  ASSERT_TRUE(accepted.await_suspend(std::noop_coroutine()));
  engine->RequestStop();
  engine->RequestStop();
  engine->WaitStopped();
  engine->WaitStopped();
  EXPECT_TRUE(accepted.await_resume().ok());
  auto rejected = engine->EncodeAsync({}, poster);
  ASSERT_FALSE(rejected.await_suspend(std::noop_coroutine()));
  EXPECT_FALSE(rejected.await_resume().ok());
  EXPECT_FALSE(engine->Decode(*ids).ok());
}

TEST(EngineTest, CoreSupportsInferenceAndForwardsFailure) {
  auto pool = TokenizerPool::CreateForTest({std::make_shared<FakeTokenizer>()}, 1);
  ASSERT_TRUE(pool.ok());
  auto created = Engine::CreateForTest(std::move(*pool),
                                       test::MakeCore(InternalError("failure")));
  ASSERT_TRUE(created.ok());
  auto engine = std::move(*created);
  EXPECT_TRUE(engine->HasInference());
  test::ManualPoster poster;
  Status failure;
  engine->SetFailureHook([&](Status s) { failure = std::move(s); });
  auto stream = engine->Embed({"ab"}, poster.poster());
  ASSERT_TRUE(poster.WaitReady(stream));
  auto terminal = stream.Next().await_resume();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->error.message(), "failure");
  engine->RequestStop();
  engine->WaitStopped();
  EXPECT_EQ(failure.message(), "failure");
}

TEST(EngineTest, AllocatesUniqueNonzeroIdsAcrossConcurrentSessions) {
  auto engine = test::MakeEngine(test::MakeCore(), 32);
  std::vector<std::future<RequestId>> tasks;
  for (int i = 0; i < 16; ++i) {
    tasks.push_back(std::async(std::launch::async, [&, i]() -> RequestId {
      test::ManualPoster poster;
      if (i % 2) {
        auto stream = engine->Embed({"ab"}, poster.poster());
        if (!poster.WaitReady(stream)) return 0;
        auto event = stream.Next().await_resume();
        if (!event) return 0;
        EXPECT_EQ(event->error.code(), absl::StatusCode::kUnimplemented);
        return event->request_id;
      }
      GenerationInput input;
      input.prompt = "ab";
      auto stream = engine->Generate(std::move(input), poster.poster());
      while (poster.WaitReady(stream)) {
        auto event = stream.Next().await_resume();
        if (!event) break;
        if (event->kind == CompletionEvent::Kind::kTerminal) {
          EXPECT_TRUE(event->error.ok());
          return event->request_id;
        }
      }
      return 0;
    }));
  }
  std::vector<RequestId> ids;
  for (auto& task : tasks) ids.push_back(task.get());
  std::sort(ids.begin(), ids.end());
  for (std::size_t i = 0; i < ids.size(); ++i) EXPECT_EQ(ids[i], i + 1);
}

TEST(EngineTest, ExplicitCancelUsesTheStartedId) {
  test::PausedSession session;
  test::ManualPoster poster;
  GenerationInput input;
  input.prompt = "ab";
  auto stream = session.engine->Generate(std::move(input), poster.poster());
  ASSERT_TRUE(poster.WaitReady(stream));
  auto started = stream.Next().await_resume();
  ASSERT_TRUE(started);
  ASSERT_EQ(started->kind, CompletionEvent::Kind::kStarted);
  session.engine->Cancel(started->request_id);
  session.DrainCommands();
  EXPECT_TRUE(session.cancelled);
  StreamEvent aborted;
  aborted.terminal = true;
  aborted.reason = FinishReason::kAborted;
  session.producer.Push(std::move(aborted));
  ASSERT_TRUE(poster.WaitReady(stream));
  EXPECT_EQ(stream.Next().await_resume()->reason, FinishReason::kAborted);
}

TEST(EngineTest, CancelRacingWithSubmissionReachesTheCommandQueue) {
  EngineCommandQueue* queue;
  auto pool = TokenizerPool::CreateForTest({std::make_shared<FakeTokenizer>()}, 1);
  ASSERT_TRUE(pool.ok());
  SessionResources resources(std::move(*pool), test::ManualCore(queue));
  EventStreamProducer<CompletionEvent> producer{TaskPoster{}};
  auto stream = producer.MakeStream();
  // Cancellation after the encode check but before the abort hook is installed.
  stream.Cancel();
  auto submitted = resources.Submit({97}, {}, {}, producer);
  ASSERT_TRUE(submitted.ok());
  bool cancelled = false;
  queue->DrainTo([&](EngineCommand& command) {
    if (auto* cancel = std::get_if<CancelCommand>(&command)) {
      EXPECT_EQ(cancel->id, submitted->id);
      EXPECT_TRUE(cancel->from_stream);
      cancelled = true;
    }
  });
  EXPECT_TRUE(cancelled);
}

}  // namespace
}  // namespace inferx
