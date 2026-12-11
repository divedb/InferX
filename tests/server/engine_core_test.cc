#include <gtest/gtest.h>

#include <memory>
#include <utility>
#include <vector>

#include "server/engine_core.h"
#include "server/serving_types.h"

// Unit tests for the EngineCore API stub: id minting and the
// RequestStream terminal semantics (the real engine thread loop lands
// with the engine integration; see docs/server_design.md).
namespace inferx::server {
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
  auto stream = engine->Submit(Request(engine->AllocateId(), {1, 2, 3}),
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
  auto stream = engine->Submit(Request(engine->AllocateId(), {5}),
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

TEST(EngineCoreTest, CreateReportsPendingIntegration) {
  auto status = EngineCore::Create(ModelConfig{}, CacheConfig{},
                                   SchedulerConfig{}, ExecutionConfig{},
                                   ParallelConfig{});
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kUnimplemented);
}

}  // namespace
}  // namespace inferx::server
