#ifndef INFERX_CORE_EVENT_STREAM_H_
#define INFERX_CORE_EVENT_STREAM_H_

#include <coroutine>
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
/// Threading: all methods are thread-safe. Backpressure: events queue
/// without bound; producers enforce caps (the engine's
/// max_pending_tokens, when it lands).
template <typename Event>
class EventStream {
 public:
  class NextAwaiter;

  /// \brief Awaits the next event. Returns nullopt once the terminal
  ///        event has been consumed (stream ended).
  NextAwaiter Next();

  /// \brief Terminal delivered and consumed.
  bool finished() const;

  /// \brief Requests abort (idempotent, any thread): triggers the
  ///        producer-installed abort hook.
  void Cancel();

  /// \brief Dropping a live stream cancels it — a consumer that walks
  ///        away must not leave the producer generating into the void.
  ///        Idempotent after the terminal.
  ~EventStream();

  EventStream(EventStream&&) = default;
  EventStream& operator=(EventStream&&) = default;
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
    /// Installed by the producer; forwards cancellation.
    std::function<void()> abort_hook ABSL_GUARDED_BY(mu);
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
  ///        path). Replacing an earlier hook is allowed.
  void SetAbortHook(std::function<void()> hook);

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
    absl::MutexLock lock(state_->mu);
    if (state_->events.empty()) {
      return std::nullopt;  // Terminal already consumed.
    }
    Event event = std::move(state_->events.front());
    state_->events.pop_front();
    if (detail::IsTerminalEvent(event)) state_->ended = true;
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
    hook = state_->abort_hook;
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
  std::coroutine_handle<> to_resume;
  {
    absl::MutexLock lock(state_->mu);
    if (state_->terminated) return;
    state_->terminated = detail::IsTerminalEvent(event);
    state_->events.push_back(std::move(event));
    to_resume = std::exchange(state_->waiter, std::coroutine_handle<>{});
  }
  if (to_resume) {
    state_->poster.post([to_resume] { to_resume.resume(); });
  }
}

template <typename Event>
inline void EventStreamProducer<Event>::SetAbortHook(
    std::function<void()> hook) {
  absl::MutexLock lock(state_->mu);
  state_->abort_hook = std::move(hook);
}

}  // namespace inferx

#endif  // INFERX_CORE_EVENT_STREAM_H_
