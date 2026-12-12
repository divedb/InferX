#ifndef INFERX_CORE_EVENT_STREAM_H_
#define INFERX_CORE_EVENT_STREAM_H_

#include <atomic>
#include <coroutine>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

#include "absl/synchronization/mutex.h"
#include "inferx/core/task_poster.h"

namespace inferx {

namespace detail {

/// \brief Terminal-event detection by member probing: an event is
///        terminal when its `bool terminal` member says so (StreamEvent,
///        EmbeddingEvent) or its `kind` equals kTerminal
///        (CompletionEvent); events without a terminal marker treat
///        every event as terminal (single-shot streams).
template <typename Event>
bool IsTerminalEvent(const Event& event) {
  if constexpr (requires { event.terminal; }) {
    return event.terminal;
  } else if constexpr (requires { event.kind; }) {
    using Kind = decltype(event.kind);
    return event.kind == Kind::kTerminal;
  } else {
    return true;
  }
}

/// \brief An event's contribution to the pending backlog: events that
///        carry a token batch count their tokens (the engine's
///        max_pending_tokens signal); everything else counts one.
template <typename Event>
std::int64_t PendingWeight(const Event& event) {
  if constexpr (requires { event.tokens; }) {
    return static_cast<std::int64_t>(event.tokens.size());
  }
  return 1;
}

}  // namespace detail

template <typename Event>
class EventStreamProducer;

/// \brief A single-consumer, single-producer event stream over coroutine
///        suspension: the pull side awaits Next(), the producer side
///        pushes events from any thread; the consumer always resumes on
///        the event loop pinned by the TaskPoster at stream creation.
///
/// The engine's RequestStream (token deliveries) and the serving
/// core's CompletionStream (text deltas) are both EventStreams — only
/// the event type differs (docs/server_design.md §4, §5.5).
///
/// Threading: all methods are thread-safe. Backpressure: the queue
/// itself stays unbounded, but it counts undelivered event weight
/// (`pending`, in tokens where events carry token batches) — the
/// producer pauses generation when the backlog exceeds its cap and a
/// consumer drain below the resume threshold fires the drain hook
/// (docs/design_review.md §5.6).
template <typename Event>
class EventStream {
 public:
  class NextAwaiter;

  /// \brief Awaits the next event. Returns nullopt once the terminal
  ///        event has been consumed (stream ended).
  NextAwaiter Next();

  /// \brief Terminal delivered and consumed.
  bool finished() const;

  /// \brief The undelivered backlog in event units — tokens where the
  ///        event type carries a token batch (producer-side pause
  ///        signal). Read-only, any thread.
  std::int64_t pending() const {
    return state_ == nullptr ? 0
                             : state_->pending.load(std::memory_order_relaxed);
  }

  /// \brief Requests abort (idempotent, any thread): triggers the
  ///        producer-installed abort hook.
  void Cancel();

  /// \brief Dropping a live stream cancels it — a consumer that walks
  ///        away must not leave the producer generating into the void.
  ///        Idempotent after the terminal.
  ~EventStream();

  EventStream(EventStream&&) = default;
  EventStream& operator=(EventStream&& other) noexcept {
    if (this != &other) {
      Cancel();  // Replacing a live consumer also drops its request.
      state_ = std::move(other.state_);
    }
    return *this;
  }
  EventStream(const EventStream&) = delete;
  EventStream& operator=(const EventStream&) = delete;

 private:
  friend class EventStreamProducer<Event>;

  struct State {
    absl::Mutex mu;
    std::deque<Event> events ABSL_GUARDED_BY(mu);
    /// Set when the terminal event has been queued; later pushes are
    /// dropped (producers may emit trailing batches after aborting).
    bool terminated ABSL_GUARDED_BY(mu) = false;
    /// Set when the terminal event has been consumed by Next().
    bool ended ABSL_GUARDED_BY(mu) = false;
    std::coroutine_handle<> waiter ABSL_GUARDED_BY(mu);
    // Cancellation can precede hook installation (e.g. during encoding).
    bool cancelled ABSL_GUARDED_BY(mu) = false;
    /// Installed by the producer; forwards cancellation.
    std::function<void()> abort_hook ABSL_GUARDED_BY(mu);
    /// Undelivered event weight (PendingWeight units): Push adds, the
    ///        consumer's await_resume subtracts. Atomic because the
    ///        producer reads it off the consumer's lock cadence.
    std::atomic<std::int64_t> pending{0};
    /// The one-shot resume trigger: while armed, the pop that leaves
    ///        fewer than `drain_below` pending units runs `drain_hook`
    ///        once, on the consumer's thread (the engine's resume path —
    ///        the hook enqueues a ResumeCommand).
    std::function<void()> drain_hook ABSL_GUARDED_BY(mu);
    std::int64_t drain_below ABSL_GUARDED_BY(mu) = 0;
    bool drain_armed ABSL_GUARDED_BY(mu) = false;
    TaskPoster poster;
  };

  EventStream() = default;
  explicit EventStream(std::shared_ptr<State> state)
      : state_(std::move(state)) {}

  std::shared_ptr<State> state_;
};

/// \brief Producer-side handle: creates the stream, pushes events, and
///        installs the abort hook the consumer's Cancel() triggers.
///        Copyable (copies share the stream state) so hooks and worker
///        coroutines can hold one. Create one per stream; Push and
///        SetAbortHook are thread-safe.
template <typename Event>
class EventStreamProducer {
 public:
  EventStreamProducer() = default;

  /// \brief Creates the stream state pinned to the consumer's event
  ///        loop (\p poster): every event delivery and Next()
  ///        resumption happens there.
  explicit EventStreamProducer(TaskPoster poster);

  EventStreamProducer(const EventStreamProducer&) = default;
  EventStreamProducer& operator=(const EventStreamProducer&) = default;

  /// \brief Mints the consumer-side handle (shares the state).
  EventStream<Event> MakeStream() const;

  /// \brief Queue an event and resume a suspended consumer. Events
  ///        after the terminal are dropped. Any thread, any time.
  void Push(Event event);

  /// \brief Installs the hook triggered by EventStream::Cancel
  ///        (typically forwards to the underlying generation's abort
  ///        path). A late hook runs immediately if already cancelled.
  ///        Once terminal, hooks are discarded without being invoked.
  void SetAbortHook(std::function<void()> hook);

  bool CancellationRequested() const {
    absl::MutexLock lock(state_->mu);
    return state_->cancelled;
  }

  /// \brief The undelivered backlog in event units (tokens where the
  ///        event carries a token batch). Any thread.
  std::int64_t pending() const {
    return state_->pending.load(std::memory_order_relaxed);
  }

  /// \brief Arms the drain hook: the next pop that leaves fewer than
  ///        `threshold` pending units runs `hook` once, on the
  ///        consumer's thread. Firing disarms; re-arm per pause.
  void ArmDrain(std::int64_t threshold, std::function<void()> hook);

  /// \brief Cancels an armed drain hook (resumed by another path, or
  ///        the request went terminal).
  void DisarmDrain();

 private:
  std::shared_ptr<typename EventStream<Event>::State> state_;
};

/// \brief The awaiter returned by EventStream::Next(). Ready when an
///        event is queued or the stream has ended; otherwise suspends
///        the consumer until the producer pushes.
template <typename Event>
class EventStream<Event>::NextAwaiter {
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

  std::optional<Event> await_resume() {
    std::function<void()> drain;
    std::optional<Event> event;
    {
      absl::MutexLock lock(state_->mu);
      if (state_->events.empty()) {
        return std::nullopt;  // Terminal already consumed.
      }
      Event front = std::move(state_->events.front());
      state_->events.pop_front();
      const std::int64_t weight = detail::PendingWeight(front);
      if (detail::IsTerminalEvent(front)) state_->ended = true;
      const std::int64_t remaining =
          state_->pending.fetch_sub(weight, std::memory_order_relaxed) - weight;
      if (state_->drain_armed && !state_->cancelled &&
          remaining < state_->drain_below) {
        state_->drain_armed = false;
        drain = std::move(state_->drain_hook);
      }
      event = std::move(front);
    }
    // After the lock: the hook enqueues a command; it must not run
    // under the consumer's mutex.
    if (drain) drain();
    return event;
  }

 private:
  std::shared_ptr<State> state_;
};

// ---------------------------------------------------------------------------
// Inline implementations.

template <typename Event>
inline typename EventStream<Event>::NextAwaiter EventStream<Event>::Next() {
  return NextAwaiter(state_);
}

template <typename Event>
inline bool EventStream<Event>::finished() const {
  if (!state_) return true;  // Moved-from: nothing left to finish.
  absl::MutexLock lock(state_->mu);
  return state_->ended;
}

template <typename Event>
inline void EventStream<Event>::Cancel() {
  if (!state_) return;  // Moved-from / default.
  std::function<void()> hook;
  {
    absl::MutexLock lock(state_->mu);
    if (state_->terminated || state_->cancelled) return;
    state_->cancelled = true;
    hook.swap(state_->abort_hook);
  }
  if (hook) hook();
}

template <typename Event>
inline EventStream<Event>::~EventStream() {
  Cancel();
}

template <typename Event>
inline EventStreamProducer<Event>::EventStreamProducer(TaskPoster poster)
    : state_(std::make_shared<typename EventStream<Event>::State>()) {
  state_->poster = std::move(poster);
}

template <typename Event>
inline EventStream<Event> EventStreamProducer<Event>::MakeStream() const {
  return EventStream<Event>{state_};
}

template <typename Event>
inline void EventStreamProducer<Event>::Push(Event event) {
  const std::int64_t weight = detail::PendingWeight(event);
  std::coroutine_handle<> to_resume;
  // Destroy captures outside the lock: they may own another stream.
  std::function<void()> retired_abort;
  std::function<void()> retired_drain;
  {
    absl::MutexLock lock(state_->mu);
    if (state_->terminated) return;
    state_->terminated = detail::IsTerminalEvent(event);
    if (state_->terminated) {
      retired_abort.swap(state_->abort_hook);
      retired_drain.swap(state_->drain_hook);
      state_->drain_armed = false;
    }
    state_->events.push_back(std::move(event));
    state_->pending.fetch_add(weight, std::memory_order_relaxed);
    to_resume = std::exchange(state_->waiter, std::coroutine_handle<>{});
  }
  if (to_resume) {
    state_->poster.post([to_resume] { to_resume.resume(); });
  }
}

template <typename Event>
inline void EventStreamProducer<Event>::ArmDrain(std::int64_t threshold,
                                                 std::function<void()> hook) {
  absl::MutexLock lock(state_->mu);
  if (state_->terminated || state_->cancelled) return;
  state_->drain_below = threshold;
  state_->drain_hook.swap(hook);
  state_->drain_armed = true;
}

template <typename Event>
inline void EventStreamProducer<Event>::DisarmDrain() {
  std::function<void()> retired;
  absl::MutexLock lock(state_->mu);
  state_->drain_armed = false;
  retired.swap(state_->drain_hook);
}

template <typename Event>
inline void EventStreamProducer<Event>::SetAbortHook(
    std::function<void()> hook) {
  {
    absl::MutexLock lock(state_->mu);
    if (state_->terminated) return;
    if (!state_->cancelled) {
      state_->abort_hook.swap(hook);
      return;
    }
  }
  if (hook) hook();
}

}  // namespace inferx

#endif  // INFERX_CORE_EVENT_STREAM_H_
