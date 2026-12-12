#ifndef INFERX_ENGINE_ENGINE_LOOP_H_
#define INFERX_ENGINE_ENGINE_LOOP_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/engine/command_queue.h"
#include "inferx/engine/output_processor.h"
#include "inferx/engine/scheduler_output.h"
#include "inferx/tokenizer/id.h"

namespace inferx {

class Scheduler;
class ModelRunner;

namespace attn {
class AttentionRuntime;
}  // namespace attn

/// \brief Executes one scheduler step. ModelRunner in production;
///        canned implementations in the engine-loop tests.
class StepExecutor {
 public:
  virtual ~StepExecutor() = default;

  /// \brief Runs `step` and answers with per-request samples, in the
  ///        SchedulerOutput::scheduled order.
  [[nodiscard]] virtual StatusOr<ModelRunnerOutput> Execute(
      const SchedulerOutput& step) = 0;
};

/// \brief Adapts a ModelRunner (single rank or a TP group) to
///        StepExecutor: the production executor.
class ModelRunnerStepExecutor final : public StepExecutor {
 public:
  /// \param runner Borrowed; must outlive the executor (the engine
  ///               core's runner does).
  explicit ModelRunnerStepExecutor(ModelRunner* runner) : runner_(runner) {}

  [[nodiscard]] StatusOr<ModelRunnerOutput> Execute(
      const SchedulerOutput& step) override;

 private:
  ModelRunner* runner_;
};

/// \brief The engine thread's loop: scheduler, step executor, and
///        output pump driven by the command queue
///        (docs/design_review.md §4, §5.2).
///
/// This is the body worker_main.cc sketched for a world of IPC worker
/// processes, rebuilt in-process for the serving path: one thread,
/// condvar wake-ups (no polling), and an output processor that owns
/// the request→stream registry. The finish pass runs on every
/// iteration — including steps that schedule nothing — so a request
/// finishing can never strand its terminal event (P0-3, by
/// construction).
///
/// Threading: Run() (or repeated StepOnce()) must have exactly one
/// caller at a time — the engine thread. All other interaction goes
/// through the command queue (thread-safe).
class EngineLoop {
 public:
  /// \brief Builds the loop over a borrowed attention runtime.
  ///
  /// \param config          Scheduler policy (queue_capacity also
  ///                        bounds the command queue's submits).
  /// \param eos_token_ids   The model's EOS vocabulary (finish
  ///                        detection).
  /// \param attention       The cache facade's runtime — borrowed, not
  ///                        owned: the ModelRunner owns it in
  ///                        production, the test fixture in tests. It
  ///                        must outlive this loop.
  /// \param executor        The step executor to drive.
  EngineLoop(SchedulerConfig config, std::vector<TokenId> eos_token_ids,
             attn::AttentionRuntime& attention,
             std::unique_ptr<StepExecutor> executor);

  ~EngineLoop();

  EngineLoop(const EngineLoop&) = delete;
  EngineLoop& operator=(const EngineLoop&) = delete;

  /// \brief The submission surface (HTTP threads push here).
  [[nodiscard]] StatusOr<RequestStream> Submit(GenerateRequest request,
                                                TaskPoster poster);

  EngineCommandQueue& queue() { return *queue_; }

  /// \brief The delivery side (engine thread only, plus tests).
  OutputProcessor& outputs() { return outputs_; }

  /// \brief The scheduler (engine thread only, plus tests).
  Scheduler& scheduler();

  /// \brief Runs until a Stop command or a fatal error.
  ///
  /// Sleeps while idle (woken by a command or schedulable work). On a
  /// fatal error the failure hook fires once from this thread, every
  /// live stream receives a kError terminal, and submits still queued
  /// are failed — no consumer can hang on a dying engine. On a clean
  /// stop the same cleanup runs with a shutdown status.
  void Run();

  /// \brief One iteration: drain commands → schedule → execute →
  ///        update → pump tokens → deliver finishes.
  ///
  /// Deterministic tests drive the loop with this instead of Run().
  /// Never blocks (only Run() waits).
  ///
  /// \return OK, or the fatal status that must stop the loop.
  [[nodiscard]] Status StepOnce();

  /// \brief Installs the fatal-error hook (invoked once, from the
  ///        engine thread). Thread-safe.
  void SetFailureHook(std::function<void(Status)> hook);

  /// \brief Test seam: fires the failure hook exactly as the engine
  ///        thread does on a fatal error (once, from the caller).
  void FireFailureForTest(Status status) { FireFailure(std::move(status)); }

  /// \brief True once a Stop command was drained.
  bool stop_requested() const { return stop_; }

 private:
  /// Applies every queued command to the scheduler. Sets stop_ on Stop.
  void DrainCommands();

  /// One command's submit: translate to the engine Request on this
  /// thread (P2-11), admit, register the stream — or deliver the
  /// rejection as the stream's terminal.
  void SubmitToScheduler(SubmitCommand& submit);

  /// Output backpressure (docs/design_review.md §5.6): a request whose
  /// stream backlog tops `max_pending_tokens_` is paused in the
  /// scheduler and its drain hook armed at cap/2 — the consumer's
  /// drain enqueues a ResumeCommand which lands back in
  /// DrainCommands.
  void ApplyBackpressure(const ModelRunnerOutput& result);

  /// Pops every finished request and delivers its terminal.
  void FinishPass();

  /// Fires the failure hook exactly once. Any thread.
  void FireFailure(Status status);

  // Consumer callbacks borrow this queue weakly and may outlive the loop.
  const std::shared_ptr<EngineCommandQueue> queue_;
  OutputProcessor outputs_;
  /// Per-request undelivered-token cap; <= 0 disables backpressure.
  const std::int64_t max_pending_tokens_;
  std::unique_ptr<StepExecutor> executor_;
  /// Owned, but constructed against the borrowed attention runtime.
  std::unique_ptr<Scheduler> scheduler_;

  absl::Mutex hook_mu_;
  std::function<void(Status)> failure_hook_ ABSL_GUARDED_BY(hook_mu_);

  bool stop_ = false;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_ENGINE_LOOP_H_
