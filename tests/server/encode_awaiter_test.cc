#include <gtest/gtest.h>

#include <chrono>
#include <coroutine>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "fake_tokenizer.h"
#include "server/tokenizer_pool.h"

namespace inferx::server {
namespace {

/// Thread-safe fake TaskPoster: collects posted functions; the test
/// executes them explicitly, so resumption order is observable.
class FakePoster {
 public:
  TaskPoster poster() {
    TaskPoster p;
    p.post = [this](std::function<void()> fn) { Push(std::move(fn)); };
    p.post_after = [this](std::function<void()> fn, double) {
      Push(std::move(fn));
    };
    return p;
  }

  std::optional<std::function<void()>> TryPop() {
    absl::MutexLock lock(mu_);
    if (posted_.empty()) return std::nullopt;
    auto fn = std::move(posted_.front());
    posted_.pop_front();
    return fn;
  }

  bool empty() const {
    absl::MutexLock lock(mu_);
    return posted_.empty();
  }

 private:
  void Push(std::function<void()> fn) {
    absl::MutexLock lock(mu_);
    posted_.push_back(std::move(fn));
  }

  mutable absl::Mutex mu_;
  std::deque<std::function<void()>> posted_ ABSL_GUARDED_BY(mu_);
};

struct RunOutput {
  bool done = false;
  StatusOr<std::vector<TokenId>> result{std::vector<TokenId>{}};
};

/// Minimal eager coroutine: co_awaits one EncodeAwaitable and records
/// the outcome. Starts on creation, suspends only inside the co_await,
/// and is destroyed by the owning MiniTask.
class MiniTask {
 public:
  struct promise_type {
    RunOutput* out = nullptr;
    std::suspend_never initial_suspend() { return {}; }
    std::suspend_always final_suspend() noexcept { return {}; }
    MiniTask get_return_object() {
      return MiniTask{
          std::coroutine_handle<promise_type>::from_promise(*this)};
    }
    void return_void() {}
    void unhandled_exception() { std::terminate(); }
  };

  explicit MiniTask(std::coroutine_handle<promise_type> handle)
      : handle_(handle) {}
  MiniTask(MiniTask&& other) noexcept
      : handle_(std::exchange(other.handle_, {})) {}
  MiniTask(const MiniTask&) = delete;
  MiniTask& operator=(const MiniTask&) = delete;
  ~MiniTask() {
    if (handle_) handle_.destroy();
  }

 private:
  std::coroutine_handle<promise_type> handle_;
};

MiniTask RunOne(TokenizerPool* pool, EncodeJob job, TaskPoster poster,
                RunOutput* out) {
  out->result = co_await pool->EncodeAsync(std::move(job),
                                           std::move(poster));
  out->done = true;
}

TEST(EncodeAwaiterTest, ResumesThroughPoster) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateForTest({prompt}, /*queue_limit=*/8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  FakePoster poster;
  RunOutput out;
  EncodeJob job;
  job.text = "ab";
  MiniTask run =
      RunOne(pool->get(), std::move(job), poster.poster(), &out);

  // A pool worker completes the job and posts the resume; the test drives
  // the fake loop until the coroutine finishes.
  for (int i = 0; i < 5000 && !out.done; ++i) {
    if (auto posted = poster.TryPop()) {
      (*posted)();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  ASSERT_TRUE(out.done);
  ASSERT_TRUE(out.result.ok()) << out.result.status();
  EXPECT_EQ(out.result->size(), 2u);  // FakeTokenizer: one id per byte.
}

TEST(EncodeAwaiterTest, SyncFailureNeverSuspends) {
  auto prompt = std::make_shared<FakeTokenizer>();
  // queue_limit 0 rejects every submission synchronously.
  auto pool = TokenizerPool::CreateForTest({prompt}, /*queue_limit=*/0);
  ASSERT_TRUE(pool.ok()) << pool.status();

  FakePoster poster;
  RunOutput out;
  MiniTask run = RunOne(pool->get(), EncodeJob{}, poster.poster(), &out);

  // await_suspend returned false: the coroutine completed inline.
  EXPECT_TRUE(out.done);
  EXPECT_TRUE(poster.empty());
  ASSERT_FALSE(out.result.ok());
  EXPECT_EQ(out.result.status().code(),
            absl::StatusCode::kResourceExhausted);
}

}  // namespace
}  // namespace inferx::server
