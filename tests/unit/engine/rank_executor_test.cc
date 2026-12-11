// Unit tests for RankExecutor: the persistent per-rank execution thread
// that replaces ExecuteGroup's std::async-per-step dispatch
// (docs/design_review.md 5.5).

#include "engine/rank_executor.h"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "gtest/gtest.h"
#include "inferx/core/status.h"

namespace inferx {
namespace {

const std::thread::id kMainId = std::this_thread::get_id();

TEST(RankExecutorTest, RoundTripsStepsInOrder) {
  std::vector<int> executed;
  RankExecutor executor([&](const SchedulerOutput& step) {
    ModelRunnerOutput out;
    // The "result" encodes which step ran: one sample whose token is
    // the step's marker field.
    SampledTokens sample;
    sample.request_id = step.total_num_scheduled_tokens;
    sample.token_ids = {step.total_num_scheduled_tokens};
    out.samples.push_back(std::move(sample));
    executed.push_back(step.total_num_scheduled_tokens);
    return out;
  });

  for (int i = 1; i <= 8; ++i) {
    SchedulerOutput step;
    step.total_num_scheduled_tokens = i;
    executor.Submit(step);
    auto result = executor.Wait();
    ASSERT_TRUE(result.ok()) << result.status();
    ASSERT_EQ(result->samples.size(), 1u);
    EXPECT_EQ(result->samples[0].token_ids.front(), i);
  }
  EXPECT_EQ(executed, (std::vector<int>{1, 2, 3, 4, 5, 6, 7, 8}));
}

TEST(RankExecutorTest, RunsOnItsOwnThread) {
  std::atomic<int> worker_thread_calls{0};
  RankExecutor executor([&](const SchedulerOutput&) {
    if (std::this_thread::get_id() != kMainId) worker_thread_calls.fetch_add(1);
    return ModelRunnerOutput{};
  });

  for (int i = 0; i < 4; ++i) {
    SchedulerOutput step;
    executor.Submit(step);
    ASSERT_TRUE(executor.Wait().ok());
  }
  EXPECT_EQ(worker_thread_calls.load(), 4);
}

TEST(RankExecutorTest, ExceptionsBecomeInternalErrorAndRecover) {
  std::atomic<int> calls{0};
  RankExecutor executor([&](const SchedulerOutput&) -> StatusOr<ModelRunnerOutput> {
    if (calls.fetch_add(1) == 0) throw std::runtime_error("kaboom");
    return ModelRunnerOutput{};
  });

  SchedulerOutput step;
  executor.Submit(step);
  const auto failed = executor.Wait();
  ASSERT_FALSE(failed.ok());
  EXPECT_EQ(failed.status().code(), absl::StatusCode::kInternal);
  EXPECT_NE(failed.status().message().find("kaboom"), std::string::npos);

  // The executor survives the exception and serves the next step.
  executor.Submit(step);
  EXPECT_TRUE(executor.Wait().ok());
}

TEST(RankExecutorTest, StepErrorsPropagate) {
  RankExecutor executor([](const SchedulerOutput&) -> StatusOr<ModelRunnerOutput> {
    return InternalError("step failed");
  });
  SchedulerOutput step;
  executor.Submit(step);
  const auto result = executor.Wait();
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().message(), "step failed");
}

TEST(RankExecutorTest, DestructorJoinsAnIdleThread) {
  // Scoped: the destructor must stop and join without hanging.
  {
    RankExecutor executor([](const SchedulerOutput&) { return ModelRunnerOutput{}; });
    SchedulerOutput step;
    executor.Submit(step);
    ASSERT_TRUE(executor.Wait().ok());
  }
  SUCCEED() << "idle executor destroyed cleanly";
}

}  // namespace
}  // namespace inferx
