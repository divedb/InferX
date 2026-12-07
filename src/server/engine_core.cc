#include "server/engine_core.h"

#include <utility>

#include "absl/time/clock.h"
#include "inferx/core/logging.h"
#include "inferx/engine/worker.h"
#include "server/request_session.h"
#include "server/server_context.h"

namespace inferx::server {

StatusOr<std::unique_ptr<EngineCore>> EngineCore::Create(
    const ModelConfig& model, const CacheConfig& cache,
    const SchedulerConfig& scheduler, const ExecutionConfig& execution,
    const ParallelConfig& parallel, ServerContext* context) {
  std::unique_ptr<EngineCore> core(new EngineCore(context));
  if (parallel.tensor_parallel_size <= 1) {
    INFERX_ASSIGN_OR_RETURN(
        core->runner_, ModelRunner::Create(model, cache, scheduler, execution,
                                           parallel));
  } else {
    // In-process tensor-parallel ranks: one Worker per rank; CreateGroup
    // drives the shared lifecycle and installs the failure hooks.
    std::vector<std::unique_ptr<Worker>> ranks;
    ranks.reserve(parallel.tensor_parallel_size);
    for (int rank = 0; rank < parallel.tensor_parallel_size; ++rank) {
      ParallelConfig rank_parallel = parallel;
      rank_parallel.tensor_parallel_rank = rank;
      INFERX_ASSIGN_OR_RETURN(auto worker,
                              Worker::Create(model, rank_parallel));
      ranks.push_back(std::move(worker));
    }
    auto* raw = core.get();
    INFERX_ASSIGN_OR_RETURN(
        core->runner_,
        ModelRunner::CreateGroup(
            std::move(ranks), cache, scheduler, execution,
            [raw](const Status& status) { raw->OnEngineFailure(status); }));
  }

  // EOS ids come from the loaded model spec (identical across ranks).
  core->scheduler_ = std::make_unique<Scheduler>(
      scheduler, core->runner_->GetModelSpec().eos_token_ids,
      *core->runner_->Attention());

  core->engine_thread_ = std::thread([raw = core.get()] { raw->RunLoop(); });
  core->thread_started_ = true;
  return core;
}

EngineCore::EngineCore(ServerContext* context) : context_(context) {}

EngineCore::~EngineCore() {
  RequestStop();
  WaitStopped();
}

RequestId EngineCore::AllocateId() { return next_id_.fetch_add(1); }

void EngineCore::Submit(EngineSubmission submission) {
  bool stop;
  {
    absl::MutexLock lock(&mu_);
    stop = stop_requested_;
    if (!stop) pending_submissions_.push_back(std::move(submission));
  }
  if (stop) {
    // Reject out-of-band: no mailbox slot was taken.
    submission.session->NotifyFinished(SessionResult::Rejected(
        absl::UnavailableError("engine shutting down")));
    return;
  }
}

void EngineCore::Abort(RequestId id) {
  absl::MutexLock lock(&mu_);
  pending_aborts_.push_back(id);
}

void EngineCore::AbortAll() {
  absl::MutexLock lock(&mu_);
  abort_all_ = true;
}

SchedulerStats EngineCore::Stats() {
  absl::MutexLock lock(&mu_);
  return stats_;
}

void EngineCore::RequestStop() {
  absl::MutexLock lock(&mu_);
  stop_requested_ = true;
}

void EngineCore::WaitStopped() {
  if (thread_started_ && engine_thread_.joinable()) {
    engine_thread_.join();
  }
}

void EngineCore::OnEngineFailure(const Status& status) {
  {
    absl::MutexLock lock(&mu_);
    if (failure_.ok()) failure_ = status;
  }
  INFERX_LOG(ERROR) << "engine failure: " << status;
  // The engine thread observes the sticky failure on its next pass and
  // fails every session; RunServe's shutdown hook drains the frontend.
  if (context_ != nullptr && context_->begin_shutdown) {
    context_->begin_shutdown();
  }
}

void EngineCore::RunLoop() {
  constexpr absl::Duration kIdleSpinGuard = absl::Milliseconds(1);
  for (;;) {
    // ---- handoff: swap the mailbox under the lock --------------------
    std::vector<EngineSubmission> submissions;
    std::vector<RequestId> aborts;
    bool stop;
    bool abort_all;
    {
      absl::MutexLock lock(&mu_);
      mu_.Await(absl::Condition(
          +[](EngineCore* self) {
            return self->stop_requested_ || self->abort_all_ ||
                   !self->pending_submissions_.empty() ||
                   !self->pending_aborts_.empty() ||
                   !self->sessions_.empty();
          },
          this));
      submissions = std::move(pending_submissions_);
      pending_submissions_.clear();
      aborts = std::move(pending_aborts_);
      pending_aborts_.clear();
      stop = stop_requested_;
      abort_all = abort_all_;
      // stop_requested_/abort_all_ stay set (sticky) for the next pass.
    }

    // ---- sticky failure poisons the loop ------------------------------
    {
      absl::MutexLock lock(&mu_);
      if (!failure_.ok()) {
        FailAllSessionsLocked();
        if (context_ != nullptr) {
          context_->shutdown.store(ShutdownPhase::kCancelling,
                                   std::memory_order_relaxed);
        }
        return;  // Engine unusable; leave the thread.
      }
    }

    // ---- admissions (engine thread: Scheduler calls are safe) --------
    for (auto& submission : submissions) {
      const RequestId id = submission.request.GetRequestId();
      Status status =
          scheduler_->AddRequest(std::move(submission.request));
      if (!status.ok()) {
        submission.session->NotifyFinished(
            SessionResult::Rejected(std::move(status)));
        continue;
      }
      sessions_[id] = std::move(submission.session);
    }

    // ---- aborts -------------------------------------------------------
    if (abort_all) {
      sessions_.reserve(sessions_.size() + aborts.size());
      for (const auto& [id, session] : sessions_) aborts.push_back(id);
    }
    aborts.insert(aborts.end(), local_aborts_.begin(), local_aborts_.end());
    local_aborts_.clear();
    if (!aborts.empty()) {
      scheduler_->AbortRequests(absl::MakeSpan(aborts));
      // AbortRequests finishes RUNNING requests synchronously (they
      // surface through PopFinished below) but silently erases WAITING
      // ones, which would never produce a terminal. Track the ids we
      // aborted and reconcile after PopFinished: whatever is still
      // registered was waiting-erased.
      for (const RequestId id : aborts) {
        if (sessions_.contains(id)) abort_pending_.push_back(id);
      }
      DrainFinished();
      for (const RequestId id : abort_pending_) {
        auto it = sessions_.find(id);
        if (it == sessions_.end()) continue;  // Surfaced via PopFinished.
        SessionResult aborted;
        aborted.reason = FinishReason::kAborted;
        it->second->NotifyFinished(std::move(aborted));
        sessions_.erase(it);
      }
      abort_pending_.clear();
    }

    if (sessions_.empty()) {
      if (stop) break;  // Drained: exit.
      continue;         // Idle: back to waiting on the condition.
    }

    // ---- one engine step (src/bench/workload.cc loop shape) ----------
    auto plan = scheduler_->Schedule();
    if (!plan.ok()) {
      absl::MutexLock lock(&mu_);
      failure_ = plan.status();
      FailAllSessionsLocked();
      return;
    }
    if (plan->scheduled.empty()) {
      // Waiting-only step (KV pressure): nothing will signal us, so pace
      // the retry instead of spinning (worker_main.cc uses 1–5 ms here).
      absl::SleepFor(kIdleSpinGuard);
      continue;
    }
    auto result = runner_->ExecuteModel(*plan);
    if (!result.ok()) {
      absl::MutexLock lock(&mu_);
      failure_ = result.status();
      FailAllSessionsLocked();
      return;
    }
    if (Status status = scheduler_->UpdateFromOutput(*plan, *result);
        !status.ok()) {
      absl::MutexLock lock(&mu_);
      failure_ = status;
      FailAllSessionsLocked();
      return;
    }

    // ---- fan-out: token events, then terminal events -----------------
    for (std::size_t i = 0; i < plan->scheduled.size(); ++i) {
      auto it = sessions_.find(plan->scheduled[i].request_id);
      if (it == sessions_.end()) continue;
      const auto& tokens = result->samples[i].token_ids;
      if (!tokens.empty() &&
          !it->second->NotifyTokens(absl::MakeConstSpan(tokens))) {
        local_aborts_.push_back(plan->scheduled[i].request_id);
      }
    }
    DrainFinished();

    PublishStats();
  }
}

void EngineCore::DrainFinished() {
  while (auto finished = scheduler_->PopFinished()) {
    auto it = sessions_.find(finished->GetRequestId());
    if (it == sessions_.end()) continue;
    SessionResult terminal;
    terminal.reason = finished->GetFinishReason();
    terminal.stop_reason = finished->GetStopReason();
    terminal.num_prompt_tokens = finished->NumPromptTokens();
    auto output = finished->Output();
    terminal.output_tokens.assign(output.begin(), output.end());
    it->second->NotifyFinished(std::move(terminal));
    sessions_.erase(it);  // Engine drops its session reference here.
  }
}

void EngineCore::FailAllSessionsLocked() {
  // Called with mu_ held; every failure carries the sticky status.
  for (auto& [id, session] : sessions_) {
    session->NotifyFinished(SessionResult::Failed(failure_));
  }
  sessions_.clear();
}

void EngineCore::PublishStats() {
  absl::MutexLock lock(&mu_);
  stats_ = scheduler_->Stats();
  has_stats_ = true;
}

}  // namespace inferx::server
