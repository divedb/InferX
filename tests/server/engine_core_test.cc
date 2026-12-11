#include <gtest/gtest.h>

#include <memory>
#include <utility>
#include <vector>

#include "inferx/core/task_poster.h"
#include "inferx/engine/engine_core.h"
#include "inferx/engine/inference_service.h"
#include "inferx/engine/request_stream.h"

// Unit tests for the EngineCore API stub: id minting and the
// RequestStream terminal semantics (the real engine thread loop lands
// with the engine integration; see docs/server_design.md).
namespace inferx {
namespace {

TaskPoster NullPoster() {
  TaskPoster poster;
  poster.post = [](std::function<void()> fn) { fn(); };
  poster.post_after = [](std::function<void()> fn, double) { fn(); };
  return poster;
}

TEST(EngineCoreTest, AllocateIdsMonotonically) {
  auto engine = EngineCore::CreateForTest();
  EXPECT_EQ(engine->AllocateId(), RequestId{1});
  EXPECT_EQ(engine->AllocateId(), RequestId{2});
  EXPECT_EQ(engine->AllocateId(), RequestId{3});
}

TEST(EngineCoreTest, StubSubmitDeliversErrorTerminal) {
  auto engine = EngineCore::CreateForTest();
  auto stream = engine->Submit(GenerateRequest{.id = engine->AllocateId(),
                                                .prompt_tokens = {1, 2, 3}},
                               NullPoster());
  ASSERT_TRUE(stream.ok()) << stream.status();

  // The stub pushes the terminal synchronously: Next() is ready.
  auto first = stream->Next();
  ASSERT_TRUE(first.await_ready());
  auto event = first.await_resume();
  ASSERT_TRUE(event.has_value());
  EXPECT_TRUE(event->terminal);
  EXPECT_EQ(event->reason, FinishReason::kError);
  EXPECT_FALSE(event->error.ok());
  EXPECT_EQ(event->num_prompt_tokens, 3);

  // After the terminal is consumed the stream has ended.
  auto second = stream->Next();
  EXPECT_TRUE(second.await_ready());
  EXPECT_FALSE(second.await_resume().has_value());
  EXPECT_TRUE(stream->finished());
}

TEST(EngineCoreTest, CancelAfterTerminalIsHarmless) {
  auto engine = EngineCore::CreateForTest();
  auto stream = engine->Submit(GenerateRequest{.id = engine->AllocateId(),
                                                .prompt_tokens = {5}},
                               NullPoster());
  ASSERT_TRUE(stream.ok()) << stream.status();
  stream->Cancel();
  stream->Cancel();  // Idempotent.

  auto awaiter = stream->Next();
  ASSERT_TRUE(awaiter.await_ready());
  auto event = awaiter.await_resume();
  ASSERT_TRUE(event.has_value());
  EXPECT_EQ(event->reason, FinishReason::kError);  // Original terminal.
}

TEST(EngineCoreTest, EngineCoreIsAnInferenceService) {
  auto engine = EngineCore::CreateForTest();
  InferenceService& service = *engine;  // Interface match.

  GenerateRequest request;
  request.id = service.AllocateId();
  request.prompt_tokens = {9};
  auto stream = service.Submit(std::move(request), NullPoster());
  ASSERT_TRUE(stream.ok()) << stream.status();
  auto awaiter = stream->Next();
  ASSERT_TRUE(awaiter.await_ready());
  auto event = awaiter.await_resume();
  ASSERT_TRUE(event.has_value());
  EXPECT_TRUE(event->terminal);
  EXPECT_EQ(event->num_prompt_tokens, 1);
}

TEST(EngineCoreTest, CreateRejectsMissingModel) {
  // Create is implemented now (docs/design_review.md §5.2): with an
  // empty model config it must fail at model resolution rather than
  // the old "integration pending" UnimplementedError.
  auto status = EngineCore::Create(ModelConfig{}, CacheConfig{},
                                   SchedulerConfig{}, ExecutionConfig{},
                                   ParallelConfig{});
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace inferx::server
