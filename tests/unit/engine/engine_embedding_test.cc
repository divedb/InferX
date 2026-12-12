#include <gtest/gtest.h>

#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "fake_tokenizer.h"
#include "inferx/engine/engine.h"
#include "session_test_support.h"

namespace inferx {
namespace {

using test::ManualPoster;
using test::MakeEngine;
using test::PausedSession;

EmbeddingEvent EmbedOnce(Engine& engine,
                         EmbeddingInput input = {TextPrompt{"ab"}}) {
  ManualPoster poster;
  auto stream = engine.Embed(std::move(input), poster.poster());
  EXPECT_TRUE(poster.WaitReady(stream));
  auto event = stream.Next().await_resume();
  EXPECT_TRUE(event);
  EXPECT_TRUE(stream.finished());
  return event.value_or(EmbeddingEvent{});
}

TEST(EngineEmbeddingTest, CancelBeforeSubmissionAndWhileQueued) {
  for (bool early : {true, false}) {
    SCOPED_TRACE(early ? "before encode resumes" : "while queued");
    ManualPoster poster;
    PausedSession session;
    auto stream = session.engine->Embed({TextPrompt{"ab"}}, poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    if (early) stream.Cancel();
    poster.Drain();
    if (!early) stream.Cancel();
    session.DrainCommands();
    EXPECT_EQ(session.submitted, early ? 0u : 1u);
    if (!early) {
      EXPECT_EQ(session.max_tokens, 1);
      EXPECT_TRUE(session.cancelled);
      StreamEvent aborted;
      aborted.terminal = true;
      aborted.reason = FinishReason::kAborted;
      session.producer.Push(std::move(aborted));
      poster.Drain();
    }
    ASSERT_TRUE(stream.Next().await_ready());
    auto terminal = stream.Next().await_resume();
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->error.code(), absl::StatusCode::kCancelled);
    EXPECT_TRUE(stream.finished());
  }
}

TEST(EngineEmbeddingTest, ReturnsOnlyTheTerminalVectorAndPromptUsage) {
  const std::vector<float> vector{0.25f, -0.5f};
  auto engine = MakeEngine(test::EmbeddingCore(vector));
  auto event = EmbedOnce(*engine);
  EXPECT_TRUE(event.error.ok());
  EXPECT_EQ(event.failure, SessionFailurePhase::kNone);
  EXPECT_EQ(event.embedding, vector);
  EXPECT_EQ(event.prompt_tokens, 2u);
  EXPECT_GT(event.request_id, 0u);
  EXPECT_GT(event.created, 0);
}

TEST(EngineEmbeddingTest, CountsRenderedChatPromptTokens) {
  auto engine = MakeEngine(test::EmbeddingCore({0.25f}));
  auto event = EmbedOnce(*engine, {ChatPrompt{"[]"}});
  ASSERT_TRUE(event.error.ok()) << event.error;
  EXPECT_EQ(event.prompt_tokens, 10u);  // FakeTokenizer encodes "PROMPT[[]]".
}

TEST(EngineEmbeddingTest, BackendErrorTakesPrecedenceOverMissingVector) {
  for (const auto& error : {OkStatus(), absl::UnavailableError("offline")}) {
    auto engine = MakeEngine(test::EmbeddingCore({}, error));
    auto event = EmbedOnce(*engine);
    EXPECT_EQ(event.failure, SessionFailurePhase::kEngine);
    EXPECT_EQ(event.error.code(), error.ok() ? absl::StatusCode::kUnimplemented
                                             : error.code());
    EXPECT_TRUE(event.embedding.empty());
    EXPECT_EQ(event.prompt_tokens, 2u);
    EXPECT_GT(event.request_id, 0u);
  }
}

TEST(EngineEmbeddingTest, InvalidInputAndStoppedPoolSkipSubmission) {
  PausedSession session;
  auto& engine = session.engine;
  auto invalid = EmbedOnce(*engine, {});
  EXPECT_EQ(invalid.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(invalid.error.code(), absl::StatusCode::kInvalidArgument);
  auto stream = engine->Embed({TextPrompt{"ab"}}, {});
  ASSERT_TRUE(stream.Next().await_ready());
  EXPECT_EQ(stream.Next().await_resume()->error.code(),
            absl::StatusCode::kInvalidArgument);
  engine->RequestStop();
  engine->WaitStopped();
  auto stopped = EmbedOnce(*engine);
  EXPECT_EQ(stopped.error.code(), absl::StatusCode::kFailedPrecondition);
  session.DrainCommands();
  EXPECT_EQ(session.submitted, 0u);
}

TEST(EngineEmbeddingTest, StoppedEngineAndFullQueueAreDistinct) {
  auto bare = MakeEngine();
  bare->RequestStop();
  auto missing = EmbedOnce(*bare);
  EXPECT_EQ(missing.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(missing.error.code(), absl::StatusCode::kFailedPrecondition);
  auto full = MakeEngine(test::MakeCore(), 0);
  auto rejected = EmbedOnce(*full);
  EXPECT_EQ(rejected.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(rejected.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineEmbeddingTest, ConcurrentGenerationAndEmbeddingShareIdSequence) {
  auto engine = MakeEngine(test::EmbeddingCore({1.f}));
  ManualPoster generation_poster;
  ManualPoster embedding_poster;
  GenerationInput input;
  input.prompt = TextPrompt{"ab"};
  auto generation = engine->Generate(std::move(input), generation_poster.poster());
  auto embedding = engine->Embed({TextPrompt{"ab"}}, embedding_poster.poster());
  ASSERT_TRUE(generation_poster.WaitForPost());
  ASSERT_TRUE(embedding_poster.WaitForPost());
  std::thread other([&] { embedding_poster.Drain(); });
  generation_poster.Drain();
  other.join();

  ASSERT_TRUE(generation_poster.WaitReady(generation));
  auto started = generation.Next().await_resume();
  ASSERT_TRUE(started);
  ASSERT_EQ(started->kind, CompletionEvent::Kind::kStarted);
  ASSERT_TRUE(embedding_poster.WaitReady(embedding));
  auto event = embedding.Next().await_resume();
  ASSERT_TRUE(event);
  EXPECT_TRUE(event->error.ok());
  EXPECT_NE(event->request_id, 0u);
  EXPECT_NE(started->request_id, 0u);
  EXPECT_NE(event->request_id, started->request_id);
  EXPECT_TRUE(embedding.finished());
  while (!generation.finished()) {
    ASSERT_TRUE(generation_poster.WaitReady(generation));
    auto next = generation.Next().await_resume();
    ASSERT_TRUE(next);
    if (next->kind == CompletionEvent::Kind::kTerminal) {
      EXPECT_EQ(next->request_id, started->request_id);
      EXPECT_TRUE(next->error.ok());
    }
  }
}

}  // namespace
}  // namespace inferx
