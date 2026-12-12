#include <gtest/gtest.h>

#include <chrono>
#include <thread>
#include <utility>
#include <vector>

#include "inferx/engine/engine_core.h"
#include "test_core.h"

namespace inferx {
namespace {

using namespace std::chrono_literals;

TEST(EngineCoreTest, WorkerDeliversTokensThenOneTerminal) {
  auto core = test::MakeCore();
  auto submitted = core->Submit(Request{42, {1, 2, 3}}, {});
  ASSERT_TRUE(submitted.ok()) << submitted.status();
  auto stream = std::move(*submitted);
  std::vector<TokenId> tokens;
  const auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!stream.finished()) {
    ASSERT_LT(std::chrono::steady_clock::now(), deadline);
    if (!stream.Next().await_ready()) {
      std::this_thread::sleep_for(1ms);
      continue;
    }
    auto event = stream.Next().await_resume();
    ASSERT_TRUE(event);
    if (event->terminal) {
      EXPECT_EQ(event->reason, FinishReason::kStopped);
      EXPECT_EQ(event->num_prompt_tokens, 3);
      EXPECT_TRUE(event->error.ok());
    } else {
      tokens.insert(tokens.end(), event->tokens.begin(), event->tokens.end());
    }
  }
  EXPECT_EQ(tokens, (std::vector<TokenId>{97, 98}));
  stream.Cancel();
  stream.Cancel();
  core->Cancel(42);
  EXPECT_TRUE(stream.Next().await_ready());
  EXPECT_FALSE(stream.Next().await_resume());
}

TEST(EngineCoreTest, FatalExecutorErrorTerminatesStreamAndRejectsNewWork) {
  auto core = test::MakeCore(InternalError("executor failed"));
  auto stream = core->Submit(Request{1, {9}}, {});
  ASSERT_TRUE(stream.ok());
  core->WaitStopped();
  stream->Cancel();
  ASSERT_TRUE(stream->Next().await_ready());
  auto terminal = stream->Next().await_resume();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->reason, FinishReason::kError);
  EXPECT_EQ(terminal->error.message(), "executor failed");
  EXPECT_TRUE(stream->finished());
  EXPECT_FALSE(core->Submit(Request{2, {9}}, {}).ok());
}

TEST(EngineCoreTest, CreateRejectsMissingModel) {
  auto status = EngineCore::Create(ModelConfig{}, CacheConfig{}, SchedulerConfig{},
                                   ExecutionConfig{}, ParallelConfig{});
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.status().code(), absl::StatusCode::kInvalidArgument);
}

}  // namespace
}  // namespace inferx
