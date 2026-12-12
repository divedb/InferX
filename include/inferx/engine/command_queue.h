#ifndef INFERX_ENGINE_COMMAND_QUEUE_H_
#define INFERX_ENGINE_COMMAND_QUEUE_H_

#include <cstddef>
#include <deque>
#include <utility>
#include <variant>

#include "absl/synchronization/mutex.h"
#include "inferx/core/status.h"
#include "inferx/engine/inference_service.h"
#include "inferx/engine/request_stream.h"

namespace inferx {

/// \brief One request entering the engine: the immutable client spec
///        plus the producer side of its delivery stream.
///
/// EngineCore mints both on Submit (any thread); the engine thread
/// later translates the spec into the scheduler's mutable Request —
/// the only place that translation happens, on the engine thread
/// (docs/design_review.md §5.2, fixes P2-11).
struct SubmitCommand {
  GenerateRequest request;
  RequestStreamProducer producer;  ///< Copyable: shares the stream state.
};

/// \brief Cancels a request (idempotent; unknown ids are ignored by
///        the scheduler's AbortRequests).
struct CancelCommand {
  RequestId id = 0;
};

/// \brief Resumes a backpressure-paused request: the consumer drained
///        its stream below the resume threshold and the drain hook
///        forwarded here (docs/design_review.md §5.6). Control-class —
///        passes the submit limit like Cancel.
struct ResumeCommand {
  RequestId id = 0;
};

/// \brief Stops the engine loop (RequestStop / teardown).
struct StopCommand {};

using EngineCommand =
    std::variant<SubmitCommand, CancelCommand, ResumeCommand, StopCommand>;

/// \brief The engine's MPSC command queue: HTTP threads push, the
///        engine thread drains (docs/design_review.md §4.2).
///
/// Replaces worker_main's TryReceive polling: the engine thread sleeps
/// on the condition variable until a command arrives, stop is
/// requested, or it has schedulable work (the predicate passed to
/// WaitUntilReady) — no busy polling, no idle wake-up latency.
///
/// Stop semantics are airtight under the lock: once RequestStop marks
/// the queue stopping, every later Push fails with FailedPrecondition
/// (the status the serving layer maps to "shutting down"), so a Submit
/// can never race into a queue nobody will drain.
class EngineCommandQueue {
 public:
  /// \param limit Maximum queued Submit commands. Control commands
  ///              (Cancel/Resume/Stop) always pass — cancellation,
  ///              resume and shutdown must not be lockable out by a
  ///              submit burst.
  explicit EngineCommandQueue(std::size_t limit) : limit_(limit) {}

  /// \brief Enqueues a command. Any thread.
  ///
  /// \return OK; ResourceExhausted when the queue is full of submits;
  ///         FailedPrecondition once stopping.
  Status Push(EngineCommand command) {
    absl::MutexLock lock(&mu_);
    if (stopping_) {
      return FailedPreconditionError("engine is shutting down");
    }
    if (std::holds_alternative<SubmitCommand>(command) &&
        queue_.size() >= limit_) {
      return ResourceExhaustedError("engine command queue is full");
    }
    queue_.push_back(std::move(command));
    cv_.Signal();
    return OkStatus();
  }

  /// \brief Marks the queue stopping and enqueues Stop. Any thread;
  ///        idempotent.
  void RequestStop() {
    absl::MutexLock lock(&mu_);
    if (stopping_) return;
    stopping_ = true;
    queue_.push_back(StopCommand{});
    cv_.Signal();
  }

  /// \brief True once RequestStop has been called.
  bool stopping() const {
    absl::MutexLock lock(&mu_);
    return stopping_;
  }

  /// \brief Engine thread: blocks until a command is queued, stop is
  ///        requested, or \p has_work reports schedulable work.
  ///
  /// \p has_work is evaluated under the queue's lock — it must not
  /// touch the queue itself. It reads engine-thread-confined state
  /// (the scheduler), which only this thread mutates, so the lock is
  /// for the condition variable, not for the predicate's data.
  template <typename Pred>
  void WaitUntilReady(Pred has_work) {
    absl::MutexLock lock(&mu_);
    while (queue_.empty() && !stopping_ && !has_work()) {
      cv_.Wait(&mu_);
    }
  }

  /// \brief Engine thread: applies \p fn to every queued command, FIFO,
  ///        emptying the queue. Commands pushed while \p fn runs are
  ///        picked up by the next drain.
  template <typename Fn>
  void DrainTo(Fn fn) {
    std::deque<EngineCommand> taken;
    {
      absl::MutexLock lock(&mu_);
      taken.swap(queue_);
    }
    while (!taken.empty()) {
      fn(taken.front());
      taken.pop_front();
    }
  }

 private:
  mutable absl::Mutex mu_;
  absl::CondVar cv_ ABSL_GUARDED_BY(mu_);
  std::deque<EngineCommand> queue_ ABSL_GUARDED_BY(mu_);
  const std::size_t limit_ = 0;
  bool stopping_ ABSL_GUARDED_BY(mu_) = false;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_COMMAND_QUEUE_H_
