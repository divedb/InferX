#include "server/request_session.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "inferx/core/logging.h"

namespace inferx::server {

namespace {

/// Maps a cancel reason to the terminal error status; the HTTP layer
/// converts these to status codes or SSE error events (§9 of the design).
Status StatusForCancel(SessionCancelReason reason) {
  switch (reason) {
    case SessionCancelReason::kClientGone:
    case SessionCancelReason::kSlowClient:
      return absl::CancelledError("client disconnected");
    case SessionCancelReason::kQueueTimeout:
      return ResourceExhaustedError("queue_timeout");
    case SessionCancelReason::kRequestTimeout:
      return absl::DeadlineExceededError("request_timeout");
    case SessionCancelReason::kWriteStall:
      return absl::DeadlineExceededError("stream_write_timeout");
    case SessionCancelReason::kShutdown:
      return absl::UnavailableError("server shutting down");
  }
  return InternalError("unknown cancel reason");
}

}  // namespace

double RequestSession::MonotonicSeconds() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

SessionResult SessionResult::Rejected(Status st) {
  SessionResult r;
  r.reason = FinishReason::kError;
  r.status = std::move(st);
  return r;
}

SessionResult SessionResult::Failed(Status st) {
  SessionResult r;
  r.reason = FinishReason::kError;
  r.status = std::move(st);
  return r;
}

std::shared_ptr<RequestSession> RequestSession::Create(
    SessionKind kind, bool streaming, RequestId id,
    std::vector<std::string> stop_strings, std::size_t pending_token_bound,
    std::size_t output_byte_bound, std::size_t max_write_batch_bytes,
    std::shared_ptr<Tokenizer> decode_tokenizer) {
  return std::shared_ptr<RequestSession>(new RequestSession(
      kind, streaming, id, std::move(stop_strings), pending_token_bound,
      output_byte_bound, max_write_batch_bytes, std::move(decode_tokenizer)));
}

RequestSession::RequestSession(SessionKind kind, bool streaming,
                               RequestId id,
                               std::vector<std::string> stop_strings,
                               std::size_t pending_token_bound,
                               std::size_t output_byte_bound,
                               std::size_t max_write_batch_bytes,
                               std::shared_ptr<Tokenizer> decode_tokenizer)
    : kind_(kind),
      streaming_(streaming),
      id_(id),
      stop_strings_(std::move(stop_strings)),
      pending_token_bound_(pending_token_bound),
      output_byte_bound_(output_byte_bound),
      max_write_batch_bytes_(std::max<std::size_t>(1, max_write_batch_bytes)),
      decode_tokenizer_(std::move(decode_tokenizer)) {
  for (const auto& stop : stop_strings_) {
    if (stop.size() > 1) {
      stop_holdback_ = std::max(stop_holdback_, stop.size() - 1);
    }
  }
}

void RequestSession::SetDispatcher(std::function<void()> dispatch) {
  dispatcher_ = std::move(dispatch);
}

void RequestSession::SetAbortHook(std::function<void(RequestId)> abort) {
  abort_hook_ = std::move(abort);
}

void RequestSession::SetSink(std::shared_ptr<SessionSink> sink) {
  sink_ = std::move(sink);
}

bool RequestSession::NotifyTokens(absl::Span<const TokenId> tokens) {
  if (tokens.empty()) return true;
  bool dispatch = false;
  bool want_abort = false;
  {
    absl::MutexLock lock(&mu_);
    if (cancelled_ || terminal_delivered_) return false;
    progressed_ = true;
    if (!streaming_) return true;  // Terminal event carries all tokens.
    if (pending_tokens_ + tokens.size() > pending_token_bound_) {
      // Slow client: synthesize the terminal, ask the engine to abort.
      cancelled_ = true;
      SessionTerminal terminal;
      terminal.reason = FinishReason::kAborted;
      terminal.error = StatusForCancel(SessionCancelReason::kSlowClient);
      DeliverTerminalLocked(terminal);
      dispatch = true;
      want_abort = true;
    } else {
      pending_tokens_ += tokens.size();
      Event event;
      event.tokens.assign(tokens.begin(), tokens.end());
      events_.push_back(std::move(event));
      PostDrainLocked(&dispatch);
    }
  }
  if (want_abort && abort_hook_) abort_hook_(id_);
  if (dispatch && dispatcher_) dispatcher_();
  return !want_abort;
}

void RequestSession::NotifyFinished(SessionResult result) {
  bool dispatch = false;
  {
    absl::MutexLock lock(&mu_);
    if (terminal_delivered_) return;  // A cancel already won.
    progressed_ = true;
    Event event;
    event.is_finish = true;
    event.finish = std::move(result);
    events_.push_back(std::move(event));
    PostDrainLocked(&dispatch);
  }
  if (dispatch && dispatcher_) dispatcher_();
}

void RequestSession::Cancel(SessionCancelReason reason) {
  bool dispatch = false;
  {
    absl::MutexLock lock(&mu_);
    if (terminal_delivered_) return;
    cancelled_ = true;
    SessionTerminal terminal;
    terminal.reason = FinishReason::kAborted;
    terminal.error = StatusForCancel(reason);
    DeliverTerminalLocked(terminal);
    PostDrainLocked(&dispatch);
  }
  if (abort_hook_) abort_hook_(id_);
  if (dispatch && dispatcher_) dispatcher_();
}

bool RequestSession::finished() const {
  absl::MutexLock lock(&mu_);
  return terminal_delivered_;
}

bool RequestSession::progressed() const {
  absl::MutexLock lock(&mu_);
  return progressed_;
}

std::size_t RequestSession::pending_tokens() const {
  absl::MutexLock lock(&mu_);
  return pending_tokens_;
}

void RequestSession::PostDrainLocked(bool* dispatch) {
  if (drain_posted_) return;
  drain_posted_ = true;
  *dispatch = true;
}

void RequestSession::DeliverTerminalLocked(const SessionTerminal& terminal) {
  terminal_ = terminal;
  terminal_delivered_ = true;
  events_.clear();  // Pending token events can no longer matter.
}

// ---------------------------------------------------------------------------
// Drain — pinned frontend loop only.

void RequestSession::Drain() {
  std::vector<Event> batch;
  bool has_finish = false;
  SessionResult finish;
  {
    absl::MutexLock lock(&mu_);
    drain_posted_ = false;
    if (!terminal_delivered_) {
      batch.reserve(events_.size());
      for (auto& event : events_) {
        if (event.is_finish) {
          has_finish = true;
          finish = std::move(event.finish);
        } else {
          pending_tokens_ -= event.tokens.size();
          batch.push_back(std::move(event));
        }
      }
      events_.clear();
    }
    // When a cancel delivered the terminal, events_ was cleared at that
    // moment: fall through to the cancel-delivery path below.
  }

  // 1. Stream token batches through the detokenizer (streaming only).
  // The finish event is logically last (the engine emits tokens before
  // the terminal), so every token batch in this drain is emitted first.
  bool synthesized_stop = false;
  bool byte_capped = false;
  if (streaming_ && sink_ != nullptr && !finished()) {
    for (const auto& event : batch) {
      std::string delta;
      detok_.Push(absl::MakeConstSpan(event.tokens), *decode_tokenizer_,
                  &delta);
      const std::string& stable = detok_.text();
      // Stop strings: search the whole stable text from the watermark; a
      // match truncates output at the match position.
      if (!stop_strings_.empty()) {
        const std::size_t match = FindStop(stable, stop_watermark_);
        if (match != std::string::npos) {
          const std::size_t limit =
              std::min({match, output_byte_bound_, stable.size()});
          if (limit > sent_bytes_) {
            EmitText(absl::string_view(stable).substr(sent_bytes_,
                                                     limit - sent_bytes_));
          }
          synthesized_stop = true;
          break;
        }
        stop_watermark_ =
            stable.size() > stop_holdback_ ? stable.size() - stop_holdback_ : 0;
      }
      // Emit stable text minus the stop-prefix holdback, bounded by the
      // output byte cap.
      std::size_t emit_upto = stable.size();
      if (!stop_strings_.empty() && emit_upto > stop_holdback_) {
        emit_upto -= stop_holdback_;
      }
      emit_upto = std::min(emit_upto, output_byte_bound_);
      if (emit_upto > sent_bytes_) {
        EmitResult emitted = EmitText(absl::string_view(stable).substr(
            sent_bytes_, emit_upto - sent_bytes_));
        if (!emitted.sink_alive) {
          Cancel(SessionCancelReason::kClientGone);
          return;  // Terminal delivered; the posted drain finishes up.
        }
        if (emitted.byte_capped) {
          byte_capped = true;
          break;
        }
      }
    }
  }

  if ((synthesized_stop || byte_capped) && !has_finish) {
    // Locally synthesized finish (stop string or byte cap): deliver the
    // terminal and abort the engine request (usually already finishing).
    SessionTerminal terminal;
    terminal.reason =
        synthesized_stop ? FinishReason::kStopped : FinishReason::kLengthCapped;
    terminal.text = detok_.text().substr(0, sent_bytes_);
    terminal.completion_tokens =
        static_cast<std::uint32_t>(detok_.tokens().size());
    {
      absl::MutexLock lock(&mu_);
      if (!terminal_delivered_) DeliverTerminalLocked(terminal);
    }
    if (abort_hook_) abort_hook_(id_);
  }

  // 2. Terminal delivery (engine finish, synthesized stop, or cancel):
  //    the sink and waiter see the terminal exactly once per session.
  SessionTerminal built;
  if (has_finish) built = BuildFinishTerminal(finish);
  SessionTerminal terminal;
  std::coroutine_handle<> waiter;
  bool deliver = false;
  {
    absl::MutexLock lock(&mu_);
    if (has_finish && !terminal_delivered_) {
      DeliverTerminalLocked(built);
    }
    if (terminal_delivered_ && !terminal_dispatched_) {
      terminal_dispatched_ = true;
      terminal = terminal_;
      waiter = waiter_;
      waiter_ = {};
      deliver = true;
    }
  }
  if (deliver) {
    if (sink_) sink_->OnTerminal(terminal);
    if (waiter) waiter.resume();
  }
}

SessionTerminal RequestSession::BuildFinishTerminal(
    const SessionResult& finish) {
  SessionTerminal terminal;
  terminal.reason = finish.reason;
  terminal.stop_reason = finish.stop_reason;
  terminal.error = finish.status;
  terminal.prompt_tokens = static_cast<std::uint32_t>(finish.num_prompt_tokens);

  if (!streaming_) {
    // All output arrives at once; decode the whole sequence now.
    detok_.Push(absl::MakeConstSpan(finish.output_tokens),
                *decode_tokenizer_, nullptr);
  }
  detok_.Flush(*decode_tokenizer_);  // Exact final text into detok_.text().
  std::string full = detok_.text();
  std::size_t limit = full.size();
  if (!stop_strings_.empty()) {
    const std::size_t match = FindStop(full, 0);
    if (match != std::string::npos) limit = std::min(limit, match);
  }
  limit = std::min(limit, output_byte_bound_);
  if (sink_ != nullptr && streaming_ && limit > sent_bytes_) {
    EmitText(absl::string_view(full).substr(sent_bytes_, limit - sent_bytes_));
  }
  terminal.text = full.substr(0, limit);
  terminal.completion_tokens = static_cast<std::uint32_t>(
      finish.output_tokens.empty() ? detok_.tokens().size()
                                   : finish.output_tokens.size());
  return terminal;
}

RequestSession::EmitResult RequestSession::EmitText(absl::string_view text) {
  EmitResult result;
  if (text.empty()) return result;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::size_t chunk =
        std::min(max_write_batch_bytes_, text.size() - offset);
    if (!sink_->OnTextDelta(text.substr(offset, chunk))) {
      result.sink_alive = false;
      break;
    }
    result.bytes_sent += chunk;
    offset += chunk;
  }
  sent_bytes_ += result.bytes_sent;
  result.byte_capped = sent_bytes_ >= output_byte_bound_;
  return result;
}

std::size_t RequestSession::FindStop(const std::string& full,
                                     std::size_t from) const {
  std::size_t best = std::string::npos;
  for (const auto& stop : stop_strings_) {
    if (stop.empty()) continue;
    const std::size_t start =
        from > stop.size() ? from - stop.size() : 0;
    const std::size_t pos = full.find(stop, start);
    if (pos != std::string::npos &&
        (best == std::string::npos || pos < best)) {
      best = pos;
    }
  }
  return best;
}

std::size_t RequestSession::StopHoldbackBytes() const {
  return stop_holdback_;
}

// ---------------------------------------------------------------------------
// FinishAwaiter.

bool RequestSession::FinishAwaiter::await_ready() const {
  return session_.finished();
}

bool RequestSession::FinishAwaiter::await_suspend(
    std::coroutine_handle<> waiter) {
  absl::MutexLock lock(&session_.mu_);
  if (session_.terminal_delivered_) return false;  // Finished meanwhile.
  session_.waiter_ = waiter;
  return true;
}

SessionTerminal RequestSession::FinishAwaiter::await_resume() {
  absl::MutexLock lock(&session_.mu_);
  return session_.terminal_;
}

}  // namespace inferx::server
