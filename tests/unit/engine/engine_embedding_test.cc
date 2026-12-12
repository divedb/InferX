#include <gtest/gtest.h>

#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "fake_engine.h"
#include "fake_tokenizer.h"
#include "inferx/engine/engine.h"
#include "session_test_support.h"

namespace inferx {
namespace {

using test::ManualPoster;
using test::PausedEngine;

std::unique_ptr<Engine> MakeEngine(std::unique_ptr<InferenceService> backend,
                                   std::size_t queue_limit = 8) {
  auto pool = TokenizerPool::CreateForTest(
      {std::make_shared<FakeTokenizer>()}, queue_limit);
  return Engine::CreateForTest(std::move(pool).value(), std::move(backend)).value();
}

EmbeddingEvent EmbedOnce(Engine& engine, EmbeddingInput input = {"ab"}) {
  ManualPoster poster;
  auto stream = engine.Embed(std::move(input), poster.poster());
  if (!stream.Next().await_ready()) {
    EXPECT_TRUE(poster.WaitForPost());
    poster.Drain();
  }
  auto event = stream.Next().await_resume();
  EXPECT_TRUE(event);
  EXPECT_TRUE(stream.finished());
  return event.value_or(EmbeddingEvent{});
}

TEST(EngineEmbeddingTest, CancelBeforeAndDuringSubmission) {
  for (bool early : {true, false}) {
    SCOPED_TRACE(early ? "before encode resumes" : "inside Submit");
    ManualPoster poster;
    auto paused = std::make_unique<PausedEngine>();
    auto* backend = paused.get();
    auto engine = MakeEngine(std::move(paused));
    auto stream = engine->Embed({"ab"}, poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    if (early) {
      stream.Cancel();
    } else {
      backend->on_submit = [&] { stream.Cancel(); };
    }
    poster.Drain();
    EXPECT_EQ(backend->submitted, early ? 0u : 1u);
    if (!early) {
      EXPECT_EQ(backend->max_tokens, 1);
      EXPECT_TRUE(backend->cancelled->load());
      StreamEvent aborted;
      aborted.terminal = true;
      aborted.reason = FinishReason::kAborted;
      backend->producer.Push(std::move(aborted));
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
  auto engine = MakeEngine(std::make_unique<FakeInferenceService>(
      std::vector<TokenId>{97}, vector));
  auto event = EmbedOnce(*engine);
  EXPECT_TRUE(event.error.ok());
  EXPECT_EQ(event.failure, SessionFailurePhase::kNone);
  EXPECT_EQ(event.embedding, vector);
  EXPECT_EQ(event.prompt_tokens, 2u);
  EXPECT_GT(event.request_id, 0u);
  EXPECT_GT(event.created, 0);
}

TEST(EngineEmbeddingTest, BackendErrorTakesPrecedenceOverMissingVector) {
  for (const auto& error : {OkStatus(), absl::UnavailableError("offline")}) {
    auto engine = MakeEngine(std::make_unique<FakeInferenceService>(
        std::vector<TokenId>{97}, std::vector<float>{}, error));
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
  auto paused = std::make_unique<PausedEngine>();
  auto* backend = paused.get();
  auto engine = MakeEngine(std::move(paused));
  auto invalid = EmbedOnce(*engine, {});
  EXPECT_EQ(invalid.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(invalid.error.code(), absl::StatusCode::kInvalidArgument);
  auto stream = engine->Embed({"ab"}, {});
  ASSERT_TRUE(stream.Next().await_ready());
  EXPECT_EQ(stream.Next().await_resume()->error.code(),
            absl::StatusCode::kInvalidArgument);
  engine->RequestStop();
  engine->WaitStopped();
  auto stopped = EmbedOnce(*engine);
  EXPECT_EQ(stopped.error.code(), absl::StatusCode::kFailedPrecondition);
  EXPECT_EQ(backend->submitted, 0u);
}

TEST(EngineEmbeddingTest, MissingBackendAndFullQueueAreDistinct) {
  auto bare = MakeEngine(nullptr);
  auto missing = EmbedOnce(*bare);
  EXPECT_EQ(missing.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(missing.error.code(), absl::StatusCode::kFailedPrecondition);
  auto full = MakeEngine(std::make_unique<PausedEngine>(), 0);
  auto rejected = EmbedOnce(*full);
  EXPECT_EQ(rejected.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(rejected.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineEmbeddingTest, ConcurrentGenerationAndEmbeddingShareIdSequence) {
  auto engine = MakeEngine(std::make_unique<FakeInferenceService>(
      std::vector<TokenId>{97}, std::vector<float>{1.f}));
  ManualPoster generation_poster;
  ManualPoster embedding_poster;
  GenerationInput input;
  input.prompt = "ab";
  auto generation = engine->Generate(std::move(input), generation_poster.poster());
  auto embedding = engine->Embed({"ab"}, embedding_poster.poster());
  ASSERT_TRUE(generation_poster.WaitForPost());
  ASSERT_TRUE(embedding_poster.WaitForPost());
  std::thread other([&] { embedding_poster.Drain(); });
  generation_poster.Drain();
  other.join();

  ASSERT_TRUE(generation.Next().await_ready());
  auto started = generation.Next().await_resume();
  ASSERT_TRUE(started);
  ASSERT_EQ(started->kind, CompletionEvent::Kind::kStarted);
  ASSERT_TRUE(embedding.Next().await_ready());
  auto event = embedding.Next().await_resume();
  ASSERT_TRUE(event);
  EXPECT_TRUE(event->error.ok());
  EXPECT_NE(event->request_id, 0u);
  EXPECT_NE(started->request_id, 0u);
  EXPECT_NE(event->request_id, started->request_id);
  EXPECT_TRUE(embedding.finished());
  while (!generation.finished()) {
    ASSERT_TRUE(generation.Next().await_ready());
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
