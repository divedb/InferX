#ifndef INFERX_SERVER_ENGINE_CORE_H_
#define INFERX_SERVER_ENGINE_CORE_H_

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/model_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/engine/model_runner.h"
#include "inferx/engine/request.h"
#include "inferx/engine/scheduler.h"
#include "inferx/engine/scheduler_output.h"

namespace inferx::server {

class RequestSession;
class ServerContext;

/// \brief A request moving from a frontend thread to the engine thread.
struct EngineSubmission {
  Request request;                          ///< Fully tokenized; moved in.
  std::shared_ptr<RequestSession> session;  ///< Event sink; the core drops
                                            ///< its reference at terminal.
};

/// \brief Owns the inference engine on a private thread
///        (docs/server_design.md §5.2).
///
/// Build: Create() constructs workers and the ModelRunner synchronously on
/// the calling thread (device init, weight load, profiling, KV cache,
/// warm-up) — blocking, called before any HTTP listener exists — then
/// starts the engine thread.
///
/// Loop: the engine thread drains a mailbox of submissions and aborts
/// between steps and runs Schedule()/ExecuteModel()/UpdateFromOutput()
/// exactly like src/bench/workload.cc, fanning per-step samples and
/// terminal results out to the submitted sessions. It sleeps on a
/// condition variable when idle (no pending mailbox items, no live
/// sessions).
///
/// Threading: Submit/Abort/AbortAll/Stats/RequestStop/WaitStopped are safe
/// from any thread; every Scheduler/ModelRunner call happens on the engine
/// thread only.
class EngineCore {
 public:
  /// \brief Builds the engine per the parallel config (one rank via
  ///        ModelRunner::Create; tensor_parallel_size ranks via
  ///        Worker::Create + ModelRunner::CreateGroup) and starts the
  ///        engine thread. EOS ids come from the model spec.
  static StatusOr<std::unique_ptr<EngineCore>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler, const ExecutionConfig& execution,
      const ParallelConfig& parallel, ServerContext* context);

  ~EngineCore();

  EngineCore(const EngineCore&) = delete;
  EngineCore& operator=(const EngineCore&) = delete;

  /// \brief Engine-unique request id (also the HTTP-facing id). Any thread.
  RequestId AllocateId();

  /// \brief Enqueues a submission. Never blocks. Rejection (queue full,
  ///        shutting down) is asynchronous: the engine thread calls
  ///        Scheduler::AddRequest and reports the status via the session.
  void Submit(EngineSubmission submission);  // Any thread.

  /// \brief Requests abort of one id. Idempotent; unknown ids are ignored
  ///        by the scheduler. Any thread.
  void Abort(RequestId id);

  /// \brief Aborts everything (shutdown path). Any thread.
  void AbortAll();

  /// \brief Snapshot of the scheduler stats. Any thread.
  SchedulerStats Stats();

  /// \brief Asks the thread to stop: rejects new submissions, aborts all
  ///        remaining requests (sessions receive kAborted), exits after
  ///        the current step. Any thread; idempotent.
  void RequestStop();

  /// \brief Blocks until the engine thread exits. Any thread.
  void WaitStopped();

 private:
  EngineCore(ServerContext* context);

  void RunLoop();
  /// Pops every finished Request and delivers terminals to its session
  /// (erasing the engine's registry entry). Engine thread only.
  void DrainFinished();
  /// Worker failure hook (engine thread or a rank's async thread): makes
  /// the failure sticky and initiates frontend shutdown.
  void OnEngineFailure(const Status& status);
  /// Fails every live session with the sticky failure and clears the
  /// registry. Engine thread, with mu_ held by the caller.
  void FailAllSessionsLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);
  void PublishStats();

  // ---- guarded by mu_ --------------------------------------------------
  absl::Mutex mu_;
  std::vector<EngineSubmission> pending_submissions_ ABSL_GUARDED_BY(mu_);
  std::vector<RequestId> pending_aborts_ ABSL_GUARDED_BY(mu_);
  bool stop_requested_ ABSL_GUARDED_BY(mu_) = false;   // Sticky.
  bool abort_all_ ABSL_GUARDED_BY(mu_) = false;        // Sticky.
  SchedulerStats stats_ ABSL_GUARDED_BY(mu_);
  bool has_stats_ ABSL_GUARDED_BY(mu_) = false;
  Status failure_ ABSL_GUARDED_BY(mu_);                // Sticky failure.

  // ---- engine-thread-only ----------------------------------------------
  std::unique_ptr<ModelRunner> runner_;
  std::unique_ptr<Scheduler> scheduler_;
  absl::flat_hash_map<RequestId, std::shared_ptr<RequestSession>> sessions_;
  std::vector<RequestId> local_aborts_;  // Slow-client aborts from Notify*.
  std::vector<RequestId> abort_pending_;  // Aborts awaiting reconciliation.

  // ---- infrastructure ---------------------------------------------------
  ServerContext* context_;
  std::atomic<std::uint64_t> next_id_{1};
  std::thread engine_thread_;
  bool thread_started_ = false;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_ENGINE_CORE_H_
