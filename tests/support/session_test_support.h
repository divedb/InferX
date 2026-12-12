#ifndef INFERX_TESTS_SUPPORT_SESSION_TEST_SUPPORT_H_
#define INFERX_TESTS_SUPPORT_SESSION_TEST_SUPPORT_H_

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

#include "inferx/engine/inference_service.h"

namespace inferx::test {

/// \brief Thread-safe manual TaskPoster: posts are queued and executed
///        by the test thread's Drain(), so coroutine resumption order
///        is observable and deterministic.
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
    return ready_.wait_for(lock, std::chrono::seconds(5), [this] { return !queue_.empty(); });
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

// Single-session fake. The manual poster serializes Submit and delivery on
// the test thread. Cancellation and the engine's terminal are separate steps.
class PausedEngine final : public InferenceService {
 public:
  RequestId AllocateId() override { return 1; }

  StatusOr<RequestStream> Submit(Request request,
                                 TaskPoster poster) override {
    submitted = request.GetRequestId();
    max_tokens = request.MaxNewTokens();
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
  int max_tokens = 0;
  std::shared_ptr<std::atomic<bool>> cancelled =
      std::make_shared<std::atomic<bool>>(false);
  RequestStreamProducer producer;
};

}  // namespace inferx::test

#endif  // INFERX_TESTS_SUPPORT_SESSION_TEST_SUPPORT_H_
