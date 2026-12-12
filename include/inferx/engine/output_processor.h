#ifndef INFERX_ENGINE_OUTPUT_PROCESSOR_H_
#define INFERX_ENGINE_OUTPUT_PROCESSOR_H_

#include <cstddef>
#include <cstdint>
#include <functional>

#include "absl/container/flat_hash_map.h"
#include "inferx/core/status.h"
#include "inferx/engine/request.h"
#include "inferx/engine/request_stream.h"
#include "inferx/engine/scheduler_output.h"

namespace inferx {

/// \brief The engine's delivery side: which RequestStream belongs to
///        which request, and the translation of scheduler state into
///        stream events (docs/design_review.md §4.2, §5.2).
///
/// This replaces worker_main's LiveRequest bookkeeping (P0-2): the
/// controller-side per-request counters (computed/emitted) die with
/// it — the scheduler's Request is the single source of truth, and
/// ModelRunnerOutput already carries exactly the tokens that are real
/// output (samples are empty for a request still inside its prompt).
///
/// Threading: engine thread only. Event delivery itself is
/// thread-safe (RequestStreamProducer::Push locks internally and
/// re-pins the consumer through its TaskPoster); the producer map is
/// confined to the engine thread.
class OutputProcessor {
 public:
  /// \brief Registers the delivery stream for a request (after the
  ///        scheduler accepts it).
  void Register(RequestId id, RequestStreamProducer producer);

  /// \brief Delivers one step's token batches (after
  ///        UpdateFromOutput): every sample with tokens becomes one
  ///        non-terminal StreamEvent.
  void PumpTokens(const ModelRunnerOutput& result);

  /// \brief Undelivered generated tokens on the request's stream — the
  ///        backpressure signal (docs/design_review.md §5.6). -1 when
  ///        the request is not registered.
  std::int64_t PendingTokens(RequestId id) const;

  /// \brief Arms the request's one-shot drain hook: the consumer's pop
  ///        that leaves fewer than `threshold` pending tokens runs
  ///        `hook` once, on the consumer's thread (the resume path —
  ///        the hook enqueues a ResumeCommand). Re-arm per pause.
  void ArmDrain(RequestId id, std::int64_t threshold,
                std::function<void()> hook);

  /// \brief Delivers the terminal for a finished request and forgets
  ///        it. Exactly one terminal per registered request.
  ///
  /// A kError finish with no \p error synthesizes a generic one so
  /// the serving layer always sees a non-OK status on failures.
  void Finish(const Request& request, Status error = OkStatus());

  /// Whether the consumer of the currently registered stream cancelled.
  bool CancellationRequested(RequestId id) const {
    auto it = producers_.find(id);
    return it != producers_.end() && it->second.CancellationRequested();
  }

  /// \brief Delivers an error terminal for a registered request
  ///        (abort during shutdown, executor failure) and forgets it.
  void FailRequest(RequestId id, Status error);

  /// \brief Delivers kError terminals to every live stream (fatal
  ///        engine error, shutdown with stragglers) and clears the
  ///        registry. Idempotent.
  void FailAll(Status error);

  /// \brief Number of live producers (diagnostics and tests).
  std::size_t NumLive() const { return producers_.size(); }

  /// \brief True when the request has a registered producer.
  bool Contains(RequestId id) const { return producers_.contains(id); }

  /// \brief Delivers a kError terminal through \p producer without
  ///        touching the registry (admission failures: the request
  ///        was never registered).
  static void DeliverError(RequestStreamProducer producer, Status error);

 private:
  absl::flat_hash_map<RequestId, RequestStreamProducer> producers_;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_OUTPUT_PROCESSOR_H_
