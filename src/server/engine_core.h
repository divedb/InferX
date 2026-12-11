#ifndef INFERX_SERVER_ENGINE_CORE_H_
#define INFERX_SERVER_ENGINE_CORE_H_

#include <atomic>
#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/model_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/engine/request.h"
#include "inferx/engine/request_types.h"
#include "inferx/tokenizer/id.h"
#include "server/serving_types.h"

namespace inferx::server {

/// \brief One delivery on a RequestStream: an incremental output-token
///        batch, or the terminal event (exactly once, always last).
struct StreamEvent {
  /// Terminal marker. Terminal events carry reason/embedding/error and
  /// no tokens.
  bool terminal = false;

  /// Incremental output batch (non-terminal events only).
  std::vector<TokenId> tokens;

  // ---- Terminal fields --------------------------------------------------

  FinishReason reason = FinishReason::kStopped;
  /// Embedding vector (embedding requests only; empty for completions).
  std::vector<float> embedding;
  /// Prompt size in tokens (reported once, on the terminal event).
  int num_prompt_tokens = 0;
  /// Non-OK only when reason == kError.
  Status error;
};

/// \brief Pull-side handle of one submitted request. The HTTP handler
///        coroutine drives it with `co_await stream.Next()` — the
///        coroutine frame IS the per-request session state.
///
/// Threading: the engine thread pushes events (any thread, any time);
/// Next() suspends the caller and always resumes it on the event loop
/// wrapped by the TaskPoster pinned at Submit time. All non-awaiting
/// methods (Next aside) are thread-safe.
///
/// Backpressure: events queue without bound here today; the pending-token
/// cap that aborts slow clients (ServerConfig::max_pending_tokens) is
/// enforced by the engine once it lands.
class RequestStream {
 public:
  /// \brief Awaits the next event. Returns nullopt once the terminal
  ///        event has been consumed (stream ended).
  class NextAwaiter;
  NextAwaiter Next();

  /// \brief Terminal delivered and consumed.
  bool finished() const;

  /// \brief Requests abort (idempotent, any thread). The stream delivers
  ///        a kAborted terminal if it has not already terminated.
  void Cancel();

  RequestStream(RequestStream&&) = default;
  RequestStream& operator=(RequestStream&&) = default;
  RequestStream(const RequestStream&) = delete;
  RequestStream& operator=(const RequestStream&) = delete;

 private:
  friend class EngineCore;

  /// Shared per-request state: the engine thread appends events and
  /// resumes the suspended consumer via the pinned TaskPoster; the
  /// consumer (the handler coroutine, on its IO loop) drains them.
  struct State {
    absl::Mutex mu;
    std::deque<StreamEvent> events ABSL_GUARDED_BY(mu);
    /// Set when the terminal event has been queued; later pushes are
    /// dropped (the engine may emit trailing batches after aborting).
    bool terminated ABSL_GUARDED_BY(mu) = false;
    /// Set when the terminal event has been consumed by Next().
    bool ended ABSL_GUARDED_BY(mu) = false;
    std::coroutine_handle<> waiter ABSL_GUARDED_BY(mu);
    /// Installed by EngineCore::Submit; forwards to the engine's abort
    /// path.
    std::function<void()> abort_hook ABSL_GUARDED_BY(mu);
    TaskPoster poster;
  };

  RequestStream() = default;
  explicit RequestStream(std::shared_ptr<State> state)
      : state_(std::move(state)) {}

  /// Engine-side: queue an event and resume a suspended consumer.
  void Push(StreamEvent event);

  std::shared_ptr<State> state_;
};

/// \brief The awaiter returned by RequestStream::Next(). Ready when an
///        event is queued or the stream has ended; otherwise suspends the
///        consumer until the engine pushes.
class RequestStream::NextAwaiter {
 public:
  explicit NextAwaiter(std::shared_ptr<State> state)
      : state_(std::move(state)) {}

  NextAwaiter(const NextAwaiter&) = delete;
  NextAwaiter& operator=(const NextAwaiter&) = delete;
  // async_simple's awaiter wrapper moves the awaiter by value.
  NextAwaiter(NextAwaiter&&) = default;
  NextAwaiter& operator=(NextAwaiter&&) = default;

  bool await_ready() const noexcept {
    absl::MutexLock lock(state_->mu);
    return !state_->events.empty() || state_->ended;
  }

  void await_suspend(std::coroutine_handle<> waiter) {
    {
      absl::MutexLock lock(state_->mu);
      if (state_->events.empty() && !state_->ended) {
        state_->waiter = waiter;
        return;
      }
    }
    // Event raced in after await_ready — still on the consumer's IO
    // loop, so resuming inline is safe.
    waiter.resume();
  }

  std::optional<StreamEvent> await_resume() {
    absl::MutexLock lock(state_->mu);
    if (state_->events.empty()) {
      return std::nullopt;  // Terminal already consumed.
    }
    StreamEvent event = std::move(state_->events.front());
    state_->events.pop_front();
    if (event.terminal) state_->ended = true;
    return event;
  }

 private:
  std::shared_ptr<State> state_;
};

inline RequestStream::NextAwaiter RequestStream::Next() {
  return NextAwaiter(state_);
}

inline bool RequestStream::finished() const {
  absl::MutexLock lock(state_->mu);
  return state_->ended;
}

inline void RequestStream::Cancel() {
  std::function<void()> hook;
  {
    absl::MutexLock lock(state_->mu);
    hook = state_->abort_hook;
  }
  if (hook) hook();
}

inline void RequestStream::Push(StreamEvent event) {
  std::coroutine_handle<> to_resume;
  {
    absl::MutexLock lock(state_->mu);
    if (state_->terminated) return;
    state_->terminated = event.terminal;
    state_->events.push_back(std::move(event));
    to_resume = std::exchange(state_->waiter, std::coroutine_handle<>{});
  }
  if (to_resume) {
    state_->poster.post([to_resume] { to_resume.resume(); });
  }
}

/// \brief The serving-side wrapper over the inference engine: a
///        background engine thread running the scheduler loop plus the
///        submit/abort/stats surface the HTTP layer talks to.
///
/// This is the process boundary candidate: the Submit/RequestStream API
/// is complete enough that the engine could live behind an IPC/RPC
/// implementation without touching the HTTP layer.
///
/// CURRENT STATE: API shape only. Submit fails every request through the
/// stream's normal terminal path (kError/UnimplementedError) so the HTTP
/// completion/embedding handlers exercise their full flow; the real
/// engine-thread loop lands with the engine integration.
class EngineCore {
 public:
  /// \brief Builds the engine (model load, KV cache pool, warm-up) and
  ///        starts its thread. Not yet implemented.
  static StatusOr<std::unique_ptr<EngineCore>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler, const ExecutionConfig& execution,
      const ParallelConfig& parallel);

  /// \brief Test seam: an EngineCore with no engine behind it — ids are
  ///        real, every submission terminates with kError immediately.
  static std::unique_ptr<EngineCore> CreateForTest();

  ~EngineCore();

  EngineCore(const EngineCore&) = delete;
  EngineCore& operator=(const EngineCore&) = delete;

  /// \brief Mints request ids (thread-safe; monotonic from 1).
  RequestId AllocateId();

  /// \brief Submits a request. \p poster pins the caller's event loop:
  ///        every event delivery and Next() resumption happens there.
  ///
  /// \return The pull-side stream, or a synchronous error (queue full →
  ///         ResourceExhausted, shutting down → FailedPrecondition).
  StatusOr<RequestStream> Submit(Request request, TaskPoster poster);

  /// \brief Cancels a request (idempotent; unknown ids ignored).
  void Abort(RequestId id);

  /// \brief Engine failure hook: invoked once, from the engine thread,
  ///        when a fatal engine error forces shutdown. RunServe wires it
  ///        to HttpServer::RequestShutdown().
  void SetFailureHook(std::function<void(Status)> on_failure);

  void RequestStop();
  void WaitStopped();

 private:
  EngineCore() = default;

  std::atomic<std::uint64_t> next_id_{1};
  std::function<void(Status)> failure_hook_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_ENGINE_CORE_H_
