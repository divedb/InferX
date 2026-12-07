#ifndef INFERX_SERVER_REQUEST_SESSION_H_
#define INFERX_SERVER_REQUEST_SESSION_H_

#include <coroutine>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "server/detokenizer.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx::server {

/// \brief Which protocol surface produced the request.
enum class SessionKind : std::uint8_t {
  kChat,        ///< /v1/chat/completions
  kCompletion,  ///< /v1/completions
};

/// \brief Why a session was cancelled before its natural finish.
enum class SessionCancelReason : std::uint8_t {
  kClientGone,     ///< Client disconnected (or stream write failed).
  kSlowClient,     ///< Pending-token bound exceeded (client not draining).
  kQueueTimeout,   ///< queue_wait_timeout fired before the first event.
  kRequestTimeout, ///< Absolute request_timeout deadline.
  kWriteStall,     ///< stream_write_timeout watchdog fired.
  kShutdown,       ///< Server drain cancelled the request.
};

/// \brief Terminal result of a request, engine- or self-produced.
struct SessionResult {
  FinishReason reason = FinishReason::kStopped;
  StopReason stop_reason;                  ///< Which stop fired, if any.
  std::vector<TokenId> output_tokens;      ///< Full generated output.
  int num_prompt_tokens = 0;               ///< For usage accounting.
  Status status;                           ///< Set when reason is kError.

  /// \brief Engine-side admission or execution failure.
  static SessionResult Rejected(Status st);
  static SessionResult Failed(Status st);
};

/// \brief Terminal payload handed to the sink / awaiting coroutine after
///        detokenization (docs/server_design.md §5.3).
struct SessionTerminal {
  FinishReason reason = FinishReason::kStopped;
  StopReason stop_reason;
  std::string text;              ///< Full output text (possibly truncated).
  Status error;                  ///< Non-OK ⇒ HTTP error semantics (§9).
  std::uint32_t prompt_tokens = 0;
  std::uint32_t completion_tokens = 0;
};

/// \brief How results leave the session. Implemented by the HTTP layer
///        (SseSink). Called only on the pinned frontend loop, only from
///        RequestSession::Drain. May be null for non-streaming requests
///        (the handler coroutine consumes the terminal directly).
class SessionSink {
 public:
  virtual ~SessionSink() = default;
  /// \brief Newly stabilized text. Returns false once the write path is
  ///        dead (client gone); the session cancels the engine request.
  virtual bool OnTextDelta(absl::string_view delta) = 0;
  /// \brief Exactly one call, last call. Error/reason map per §9.
  virtual void OnTerminal(const SessionTerminal& terminal) = 0;
};

/// \brief Per-request lifecycle bridging engine events to a pinned
///        frontend loop (docs/server_design.md §5.3).
///
/// Producer side (engine thread only): NotifyTokens / NotifyFinished.
/// Consumer side (pinned loop only): Drain (via the installed dispatcher).
/// Cancel and the dispatcher callback are safe from any thread. Shared
/// state is guarded by one mutex with copy-in/copy-out critical sections;
/// neither side calls the other while holding it.
class RequestSession
    : public std::enable_shared_from_this<RequestSession> {
 public:
  /// \brief Monotonic clock in seconds (Request arrival timestamps).
  static double MonotonicSeconds();

  /// \brief Constructs a session. Wiring (dispatcher/abort hook/sink)
  ///        happens immediately after, before engine registration.
  static std::shared_ptr<RequestSession> Create(
      SessionKind kind, bool streaming, RequestId id,
      std::vector<std::string> stop_strings, std::size_t pending_token_bound,
      std::size_t output_byte_bound, std::size_t max_write_batch_bytes,
      std::shared_ptr<Tokenizer> decode_tokenizer);

  RequestId id() const noexcept { return id_; }
  SessionKind kind() const noexcept { return kind_; }
  bool streaming() const noexcept { return streaming_; }

  // ---- wiring (owner thread, before registration with the engine) ------
  /// \brief Marshals a Drain() onto the pinned loop. Must be thread-safe;
  ///        idempotent posting is fine (the session coalesces with
  ///        drain_posted_).
  void SetDispatcher(std::function<void()> dispatch);
  /// \brief Requests an engine abort for this id. Called without the
  ///        session mutex held, from any thread.
  void SetAbortHook(std::function<void(RequestId)> abort);
  /// \brief Output sink; null for non-streaming requests.
  void SetSink(std::shared_ptr<SessionSink> sink);

  /// \brief Awaiter resumed (on the pinned loop) after OnTerminal ran.
  class FinishAwaiter {
   public:
    explicit FinishAwaiter(RequestSession& session) : session_(session) {}
    bool await_ready() const;
    bool await_suspend(std::coroutine_handle<> waiter);
    SessionTerminal await_resume();

   private:
    RequestSession& session_;
  };
  FinishAwaiter AwaitFinish() { return FinishAwaiter(*this); }

  /// \brief Processes queued events: detokenizes, emits text through the
  ///        sink, applies stop strings and caps, delivers the terminal,
  ///        resumes the finish waiter. PINNED LOOP ONLY — the HTTP layer
  ///        invokes it through the installed dispatcher.
  void Drain();

  // ---- engine-thread side ----------------------------------------------
  /// \brief New tokens for a streaming session. Returns false when the
  ///        session wants the request aborted (cancelled client or
  ///        pending-token bound exceeded); EngineCore then aborts.
  bool NotifyTokens(absl::Span<const TokenId> tokens);

  /// \brief Terminal event (finish, rejection, or failure). The engine
  ///        drops its session reference right after.
  void NotifyFinished(SessionResult result);

  // ---- any thread --------------------------------------------------------
  /// \brief Idempotent cancellation: synthesizes the terminal immediately
  ///        (first terminal wins; a later engine finish is dropped) and
  ///        requests an engine abort.
  void Cancel(SessionCancelReason reason);

  bool finished() const;
  /// \brief True once any engine event (token or finish) arrived; the
  ///        queue-wait timer disarms on this.
  bool progressed() const;
  /// \brief Tokens buffered but not yet drained (write-stall watchdog).
  std::size_t pending_tokens() const;

 private:
  RequestSession(SessionKind kind, bool streaming, RequestId id,
                 std::vector<std::string> stop_strings,
                 std::size_t pending_token_bound,
                 std::size_t output_byte_bound,
                 std::size_t max_write_batch_bytes,
                 std::shared_ptr<Tokenizer> decode_tokenizer);

  struct Event {
    bool is_finish = false;
    std::vector<TokenId> tokens;  ///< Token batch (is_finish == false).
    SessionResult finish;         ///< Terminal (is_finish == true).
  };

  void PostDrainLocked(bool* dispatch) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  /// Builds the terminal for an engine finish event: decodes the full
  /// output (non-streaming), applies stop-string truncation and the byte
  /// cap, emits the final text through the sink. Pinned loop only, called
  /// outside the session mutex.
  SessionTerminal BuildFinishTerminal(const SessionResult& finish);
  void DeliverTerminalLocked(const SessionTerminal& terminal)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  /// Emits text through the sink (chunked by max_write_batch_bytes, byte
  /// capped); returns the number of bytes actually sent and whether the
  /// sink died.
  struct EmitResult {
    std::size_t bytes_sent = 0;
    bool sink_alive = true;
    bool byte_capped = false;
  };
  EmitResult EmitText(absl::string_view text);
  /// Earliest stop-string match in `full` at or after `from`, or npos.
  std::size_t FindStop(const std::string& full, std::size_t from) const;
  /// True when held-back bytes must cover stop-string prefixes.
  std::size_t StopHoldbackBytes() const;

  // Immutable after construction.
  SessionKind kind_;
  bool streaming_;
  RequestId id_;
  std::vector<std::string> stop_strings_;
  std::size_t stop_holdback_ = 0;  ///< max(stop_len) - 1 when stops exist.
  std::size_t pending_token_bound_;
  std::size_t output_byte_bound_;
  std::size_t max_write_batch_bytes_;
  std::shared_ptr<Tokenizer> decode_tokenizer_;

  // Set-once wiring, read-only afterwards.
  std::function<void()> dispatcher_;
  std::function<void(RequestId)> abort_hook_;
  std::shared_ptr<SessionSink> sink_;

  mutable absl::Mutex mu_;  // Mutable: const observers (finished/progressed)
                            // lock it from any thread.
  std::deque<Event> events_ ABSL_GUARDED_BY(mu_);
  std::size_t pending_tokens_ ABSL_GUARDED_BY(mu_) = 0;
  bool cancelled_ ABSL_GUARDED_BY(mu_) = false;
  bool progressed_ ABSL_GUARDED_BY(mu_) = false;
  bool drain_posted_ ABSL_GUARDED_BY(mu_) = false;
  bool terminal_delivered_ ABSL_GUARDED_BY(mu_) = false;
  bool terminal_dispatched_ ABSL_GUARDED_BY(mu_) = false;  // Sink/waiter saw
                                                           // it exactly once.
  SessionTerminal terminal_ ABSL_GUARDED_BY(mu_);
  std::coroutine_handle<> waiter_ ABSL_GUARDED_BY(mu_);

  // Pinned-loop-only state (no lock).
  IncrementalDetokenizer detok_{/*skip_special_tokens=*/true};
  std::size_t sent_bytes_ = 0;      ///< Text bytes already written to sink.
  std::size_t stop_watermark_ = 0;  ///< Stop-search start for next drain.
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_REQUEST_SESSION_H_
