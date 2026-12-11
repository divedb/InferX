// Unit tests for EngineCommandQueue: FIFO delivery, the submit bound,
// control-command bypass, stop semantics, and the blocking wake-up.

#include "inferx/engine/command_queue.h"

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "inferx/core/task_poster.h"

namespace inferx {
namespace {

TaskPoster InlinePoster() {
  TaskPoster poster;
  poster.post = [](std::function<void()> fn) { fn(); };
  poster.post_after = [](std::function<void()> fn, double) { fn(); };
  return poster;
}

RequestStreamProducer MakeProducer() {
  return RequestStreamProducer{InlinePoster()};
}

TEST(EngineCommandQueueTest, DrainsInFifoOrder) {
  EngineCommandQueue queue(/*limit=*/4);
  ASSERT_TRUE(queue.Push(SubmitCommand{GenerateRequest{.id = 1}, MakeProducer()})
                  .ok());
  ASSERT_TRUE(queue.Push(CancelCommand{.id = 1}).ok());
  ASSERT_TRUE(queue.Push(SubmitCommand{GenerateRequest{.id = 2}, MakeProducer()})
                  .ok());

  std::vector<std::uint64_t> kinds;  // 0=submit, 1=cancel, 2=stop
  queue.DrainTo([&](EngineCommand& command) {
    if (std::get_if<SubmitCommand>(&command)) {
      kinds.push_back(0);
    } else if (std::get_if<CancelCommand>(&command)) {
      kinds.push_back(1);
    } else {
      kinds.push_back(2);
    }
  });
  EXPECT_EQ(kinds, (std::vector<std::uint64_t>{0, 1, 0}));
}

TEST(EngineCommandQueueTest, SubmitBoundRejectsWithResourceExhausted) {
  EngineCommandQueue queue(/*limit=*/2);
  EXPECT_TRUE(queue.Push(SubmitCommand{GenerateRequest{.id = 1}, MakeProducer()})
                  .ok());
  EXPECT_TRUE(queue.Push(SubmitCommand{GenerateRequest{.id = 2}, MakeProducer()})
                  .ok());
  const Status full =
      queue.Push(SubmitCommand{GenerateRequest{.id = 3}, MakeProducer()});
  ASSERT_FALSE(full.ok());
  EXPECT_EQ(full.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineCommandQueueTest, ControlCommandsBypassTheLimit) {
  EngineCommandQueue queue(/*limit=*/1);
  ASSERT_TRUE(queue.Push(SubmitCommand{GenerateRequest{.id = 1}, MakeProducer()})
                  .ok());
  // The submit bound is exhausted, but cancel and stop still pass.
  EXPECT_TRUE(queue.Push(CancelCommand{.id = 1}).ok());
  queue.RequestStop();
  EXPECT_TRUE(queue.stopping());
}

TEST(EngineCommandQueueTest, PushFailsAfterRequestStop) {
  EngineCommandQueue queue(/*limit=*/4);
  queue.RequestStop();
  const Status rejected =
      queue.Push(SubmitCommand{GenerateRequest{.id = 1}, MakeProducer()});
  ASSERT_FALSE(rejected.ok());
  EXPECT_EQ(rejected.code(), absl::StatusCode::kFailedPrecondition);
  // Control commands are rejected too: the queue is dead, and a
  // cancel for a request that will never run is meaningless.
  EXPECT_FALSE(queue.Push(CancelCommand{.id = 1}).ok());
}

TEST(EngineCommandQueueTest, RequestStopIsIdempotent) {
  EngineCommandQueue queue(/*limit=*/4);
  queue.RequestStop();
  queue.RequestStop();
  queue.DrainTo([](EngineCommand& command) {
    EXPECT_TRUE(std::get_if<StopCommand>(&command) != nullptr);
  });
}

TEST(EngineCommandQueueTest, WaitBlocksUntilPush) {
  EngineCommandQueue queue(/*limit=*/4);
  std::atomic<bool> waiting{false};
  std::atomic<bool> woke{false};

  std::thread waiter([&] {
    waiting.store(true);
    queue.WaitUntilReady([] { return false; });
    woke.store(true);
  });

  // Wait until the waiter is inside WaitUntilReady, then wake it.
  while (!waiting.load()) std::this_thread::yield();
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_FALSE(woke.load());
  ASSERT_TRUE(
      queue.Push(SubmitCommand{GenerateRequest{.id = 1}, MakeProducer()}).ok());
  waiter.join();
  EXPECT_TRUE(woke.load());
}

TEST(EngineCommandQueueTest, WaitReturnsWhenPredicateSatisfied) {
  EngineCommandQueue queue(/*limit=*/4);
  const bool work = true;
  // The predicate is satisfied without any command: no blocking.
  queue.WaitUntilReady([&] { return work; });
  SUCCEED();
}

TEST(EngineCommandQueueTest, WaitWakesWhenStopRequested) {
  EngineCommandQueue queue(/*limit=*/4);
  std::atomic<bool> woke{false};
  std::thread waiter([&] {
    queue.WaitUntilReady([] { return false; });
    woke.store(true);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  EXPECT_FALSE(woke.load());
  queue.RequestStop();
  waiter.join();
  EXPECT_TRUE(woke.load());
}

}  // namespace
}  // namespace inferx
