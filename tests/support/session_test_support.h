#ifndef INFERX_TESTS_SUPPORT_SESSION_TEST_SUPPORT_H_
#define INFERX_TESTS_SUPPORT_SESSION_TEST_SUPPORT_H_

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

#include "fake_tokenizer.h"
#include "inferx/engine/engine.h"
#include "test_core.h"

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

  template <typename Event>
  bool WaitReady(EventStream<Event>& stream) {
    while (!stream.Next().await_ready()) {
      if (!WaitForPost()) return false;
      Drain();
    }
    return true;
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

inline std::unique_ptr<Engine> MakeEngine(
    std::unique_ptr<EngineCore> core = MakeCore(), std::size_t limit = 8,
    std::shared_ptr<Tokenizer> tokenizer = std::make_shared<FakeTokenizer>()) {
  auto service = TokenizerService::CreateForTest(std::move(tokenizer), limit);
  return Engine::CreateForTest(std::move(service).value(), std::move(core)).value();
}

// No worker races these assertions: tests decide when to drain the queue.
struct PausedSession {
  explicit PausedSession(std::size_t limit = 8) {
    auto service = TokenizerService::CreateForTest(std::make_shared<FakeTokenizer>(), limit);
    tokenizers = service->get();
    engine = Engine::CreateForTest(std::move(*service), ManualCore(queue)).value();
  }

  void DrainCommands() {
    queue->DrainTo([this](EngineCommand& command) {
      if (auto* submit = std::get_if<SubmitCommand>(&command)) {
        submitted = submit->request.GetRequestId();
        max_tokens = submit->request.MaxNewTokens();
        producer = submit->producer;
      } else if (auto* cancel = std::get_if<CancelCommand>(&command)) {
        if (cancel->id == submitted) cancelled = true;
      }
    });
  }

  std::unique_ptr<Engine> engine;
  EngineCommandQueue* queue;
  TokenizerService* tokenizers;
  RequestId submitted = 0;
  int max_tokens = 0;
  bool cancelled = false;
  RequestStreamProducer producer;
};

}  // namespace inferx::test

#endif  // INFERX_TESTS_SUPPORT_SESSION_TEST_SUPPORT_H_
