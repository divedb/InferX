#include "inferx/engine/engine_loop.h"

#include <chrono>
#include <thread>
#include <utility>

#include "inferx/core/logging.h"
#include "inferx/engine/model_runner.h"
#include "inferx/engine/request.h"
#include "inferx/engine/scheduler.h"
#include "inferx/ops/attention/runtime.h"

namespace inferx {

StatusOr<ModelRunnerOutput> ModelRunnerStepExecutor::Execute(
    const SchedulerOutput& step) {
  return runner_->ExecuteModel(step);
}

EngineLoop::EngineLoop(SchedulerConfig config, std::vector<TokenId> eos_token_ids,
                       attn::AttentionRuntime& attention,
                       std::unique_ptr<StepExecutor> executor)
    : queue_(std::make_shared<EngineCommandQueue>(config.queue_capacity)),
      max_pending_tokens_(config.max_pending_tokens),
      executor_(std::move(executor)),
      scheduler_(std::make_unique<Scheduler>(config, std::move(eos_token_ids),
                                              attention)) {}

EngineLoop::~EngineLoop() = default;

Scheduler& EngineLoop::scheduler() { return *scheduler_; }

StatusOr<RequestStream> EngineLoop::Submit(GenerateRequest request, TaskPoster poster) {
  if (request.arrival_time == 0.0) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    request.arrival_time = std::chrono::duration<double>(now).count();
  }
  const RequestId id = request.id;
  RequestStreamProducer producer{std::move(poster)};
  // Publish the stream only after acceptance. A failed submit must never
  // cancel an existing request, even if the caller reused its ID.
  INFERX_RETURN_IF_ERROR(queue_->Push(SubmitCommand{std::move(request), producer}));
  producer.SetAbortHook([weak = std::weak_ptr(queue_), id] {
    if (auto queue = weak.lock()) (void)queue->Push(CancelCommand{id});
  });
  return producer.MakeStream();
}

void EngineLoop::Run() {
  Status fatal = OkStatus();
  for (;;) {
    // Sleep until a command arrives, stop is requested, or the
    // scheduler holds schedulable work — backpressure-paused requests
    // are inert, so an all-paused engine waits for the consumer's
    // drain to enqueue the resume (evaluated under the queue's lock;
    // the scheduler is engine-thread-confined).
    queue_->WaitUntilReady([this] { return scheduler_->HasSchedulableRequests(); });

    const Status step = StepOnce();
    if (!step.ok()) {
      fatal = step;
      break;
    }
    if (stop_) break;
  }

  // Exit path — nobody will drain this queue again. Reject later
  // submits, fail the ones still queued, fail every live stream.
  queue_->RequestStop();
  const Status exit_status =
      fatal.ok() ? FailedPreconditionError("engine is shutting down") : fatal;
  if (!fatal.ok()) FireFailure(fatal);
  queue_->DrainTo([&](EngineCommand& command) {
    if (auto* submit = std::get_if<SubmitCommand>(&command)) {
      OutputProcessor::DeliverError(submit->producer, exit_status);
    }
  });
  outputs_.FailAll(exit_status);
}

Status EngineLoop::StepOnce() {
  DrainCommands();
  if (stop_) return OkStatus();

  StatusOr<SchedulerOutput> plan = scheduler_->Schedule();
  if (!plan.ok()) return plan.status();

  // Execute whenever the plan carries anything — including steps that
  // only report finished/preempted requests: the runner frees their
  // rows in RunStep's diff handling even when nothing is scheduled,
  // so notification-only steps must reach it (worker_main discarded
  // them; the rows then lingered forever).
  if (!plan->IsEmpty()) {
    StatusOr<ModelRunnerOutput> result = executor_->Execute(*plan);
    if (!result.ok()) return result.status();
    const Status updated = scheduler_->UpdateFromOutput(*plan, *result);
    if (!updated.ok()) return updated;
    // Token batches first; FinishPass below delivers the terminal
    // after them, in order, on the same stream.
    outputs_.PumpTokens(*result);
    ApplyBackpressure(*result);
  }

  // The finish pass runs on EVERY iteration — including (and
  // especially) steps that scheduled nothing (P0-3, by construction).
  FinishPass();

  // Anti-spin guard: requests exist but the plan came back empty (no
  // budget, no KV, no victims). The wait predicate would return
  // immediately, so this thread would hot-loop; a bounded sleep caps
  // it at ~1 kHz while anything external (a command) still wakes us.
  // Prefix-cache eviction (backlog) removes the wait itself.
  if (plan->IsEmpty() && scheduler_->HasRequests()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return OkStatus();
}

void EngineLoop::DrainCommands() {
  queue_->DrainTo([this](EngineCommand& command) {
    if (auto* submit = std::get_if<SubmitCommand>(&command)) {
      SubmitToScheduler(*submit);
    } else if (auto* cancel = std::get_if<CancelCommand>(&command)) {
      // The abort lands in the scheduler now; the kAborted terminal
      // flows through the finish pass of this (or the next) step.
      const std::uint64_t ids[] = {cancel->id};
      if (!scheduler_->AbortRequests(absl::MakeConstSpan(ids)).empty()) {
        INFERX_VLOG(1) << "engine aborted request " << cancel->id;
      }
    } else if (auto* resume = std::get_if<ResumeCommand>(&command)) {
      // The consumer drained below cap/2 — un-hold the request. A
      // dead id (finished/aborted meanwhile) is a no-op.
      scheduler_->SetPaused(resume->id, /*paused=*/false);
    } else if (std::get_if<StopCommand>(&command) != nullptr) {
      stop_ = true;
      // Draining the stop must also stop the queue itself: later
      // Pushes would otherwise succeed into a queue nobody drains.
      // RequestStop is idempotent; its extra Stop command is harmless.
      queue_->RequestStop();
    }
  });
}

void EngineLoop::SubmitToScheduler(SubmitCommand& submit) {
  // The one place a client spec becomes the engine's mutable Request,
  // on the engine thread (P2-11: the Request belongs here, not to the
  // submitting HTTP thread).
  Request request(submit.request.id, std::move(submit.request.prompt_tokens),
                  std::move(submit.request.sampling), submit.request.arrival_time);
  const Status admitted = scheduler_->AddRequest(std::move(request));
  if (admitted.ok()) {
    outputs_.Register(submit.request.id, submit.producer);
    INFERX_VLOG(1) << "engine admitted request " << submit.request.id;
  } else {
    // Admission rejection reaches the client through the stream's
    // normal terminal path — the handler answers 503, not a hang.
    OutputProcessor::DeliverError(submit.producer, admitted);
    INFERX_LOG(WARNING) << "engine rejected request " << submit.request.id
                        << ": " << admitted;
  }
}

void EngineLoop::ApplyBackpressure(const ModelRunnerOutput& result) {
  if (max_pending_tokens_ <= 0) return;
  for (const SampledTokens& sample : result.samples) {
    if (sample.token_ids.empty()) continue;
    const RequestId id = sample.request_id;
    if (outputs_.PendingTokens(id) <= max_pending_tokens_) continue;
    if (!scheduler_->SetPaused(id, /*paused=*/true)) continue;
    // Resume path: the consumer's pop that drains the backlog below
    // cap/2 fires the hook once — it relays the resume through the
    // command queue (the drain runs on the consumer's thread, so the
    // engine thread is woken like any other producer).
    outputs_.ArmDrain(id, max_pending_tokens_ / 2, [weak = std::weak_ptr(queue_), id] {
      if (auto queue = weak.lock()) (void)queue->Push(ResumeCommand{id});
    });
    INFERX_VLOG(1) << "engine paused request " << id
                   << " (output backlog over " << max_pending_tokens_
                   << " tokens)";
  }
}

void EngineLoop::FinishPass() {
  while (auto finished = scheduler_->PopFinished()) {
    outputs_.Finish(*finished);
    INFERX_VLOG(1) << "engine finished request "
                   << finished->GetRequestId();
  }
}

void EngineLoop::SetFailureHook(std::function<void(Status)> hook) {
  absl::MutexLock lock(&hook_mu_);
  failure_hook_ = std::move(hook);
}

void EngineLoop::FireFailure(Status status) {
  std::function<void(Status)> hook;
  {
    absl::MutexLock lock(&hook_mu_);
    hook = std::move(failure_hook_);  // Invoked exactly once.
    failure_hook_ = nullptr;
  }
  if (hook) hook(status);
}

}  // namespace inferx
