#include "inferx/engine/engine_core.h"

#include <chrono>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "inferx/core/logging.h"
#include "inferx/engine/engine_loop.h"
#include "inferx/engine/model_runner.h"
#include "inferx/engine/request.h"

namespace inferx {

// ---------------------------------------------------------------------------
// EngineCore::Impl — the real engine: one thread running the EngineLoop
// (command queue → scheduler → model runner → output processor).

class EngineCore::Impl {
 public:
  Impl(std::unique_ptr<ModelRunner> runner, const SchedulerConfig& config,
       std::vector<TokenId> eos_token_ids)
      : runner_(std::move(runner)),
        loop_(std::make_unique<EngineLoop>(
            config, std::move(eos_token_ids), *runner_->Attention(),
            std::make_unique<ModelRunnerStepExecutor>(runner_.get()))) {
    thread_ = std::thread([this] { loop_->Run(); });
  }

  ~Impl() { Stop(); }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;

  StatusOr<RequestStream> Submit(GenerateRequest request, TaskPoster poster) {
    RequestStreamProducer producer{std::move(poster)};
    RequestStream stream = producer.MakeStream();
    if (request.arrival_time == 0.0) {
      request.arrival_time = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now()
                                     .time_since_epoch())
                                 .count();
    }
    const Status pushed =
        loop_->queue().Push(SubmitCommand{std::move(request), producer});
    if (!pushed.ok()) return pushed;  // Queue full → 503; stopping → 503.
    return stream;
  }

  void Cancel(RequestId id) {
    const Status pushed = loop_->queue().Push(CancelCommand{id});
    if (!pushed.ok()) {
      INFERX_LOG(INFO) << "EngineCore::Cancel(" << id
                       << ") dropped: " << pushed;
    }
  }

  void SetFailureHook(std::function<void(Status)> hook) {
    loop_->SetFailureHook(std::move(hook));
  }

  /// \brief Fires the failure hook exactly as the engine thread does
  ///        (test seam; the hook itself is thread-safe).
  void FireFailureHook(Status status) {
    loop_->FireFailureForTest(std::move(status));
  }

  void RequestStop() { loop_->queue().RequestStop(); }

  void WaitStopped() {
    absl::MutexLock lock(&mu_);
    JoinLocked();
  }

  /// \brief Idempotent stop + join: the destructor and every public
  ///        path funnel through here.
  void Stop() {
    RequestStop();
    absl::MutexLock lock(&mu_);
    JoinLocked();
  }

 private:
  void JoinLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    if (thread_.joinable()) thread_.join();
  }

  // Declaration order is a lifetime invariant: the loop borrows the
  // runner's attention runtime and the executor borrows the runner, so
  // runner_ must outlive loop_ (destruction runs in reverse); thread_
  // is joined explicitly before anything unwinds.
  std::unique_ptr<ModelRunner> runner_;
  std::unique_ptr<EngineLoop> loop_;
  std::thread thread_;

  absl::Mutex mu_;
};

// ---------------------------------------------------------------------------
// EngineCore

StatusOr<std::unique_ptr<EngineCore>> EngineCore::Create(
    const ModelConfig& model, const CacheConfig& cache,
    const SchedulerConfig& scheduler, const ExecutionConfig& execution,
    const ParallelConfig& parallel) {
  // 1. The execution stack: model, weights, KV pool, warm-up
  //    (ModelRunner::Create drives the full Worker lifecycle).
  INFERX_ASSIGN_OR_RETURN(
      auto runner, ModelRunner::Create(model, cache, scheduler, execution, parallel));

  // 2. EOS vocabulary for the scheduler's finish detection. Copied
  //    before the runner is moved into the Impl.
  const std::vector<TokenId> eos_token_ids =
      runner->GetModelSpec().eos_token_ids;
  if (eos_token_ids.empty()) {
    return InvalidArgumentError("model declares no eos token id");
  }

  // 3. The engine thread: loop over the scheduler, the runner-backed
  //    executor, and the output processor. The loop borrows the
  //    runner's attention runtime (the cache facade) — runner_ is
  //    declared before loop_/thread_ in Impl so it outlives both.
  auto core = std::unique_ptr<EngineCore>(new EngineCore());
  core->impl_ = std::make_unique<Impl>(std::move(runner), scheduler,
                                        std::move(eos_token_ids));
  return core;
}

std::unique_ptr<EngineCore> EngineCore::CreateForTest() {
  return std::unique_ptr<EngineCore>(new EngineCore());
}

EngineCore::~EngineCore() {
  if (impl_ != nullptr) impl_->Stop();
}

RequestId EngineCore::AllocateId() {
  return next_id_.fetch_add(1, std::memory_order_relaxed);
}

StatusOr<RequestStream> EngineCore::Submit(GenerateRequest request,
                                           TaskPoster poster) {
  if (impl_ != nullptr) return impl_->Submit(std::move(request),
                                             std::move(poster));

  // ---- Test stub (CreateForTest): every submission fails through
  // the stream's normal terminal path so the HTTP handlers exercise
  // their complete flow without an engine behind them.
  Request engine_request(request.id, std::move(request.prompt_tokens),
                         std::move(request.sampling), request.arrival_time);

  RequestStreamProducer producer{std::move(poster)};
  producer.SetAbortHook([producer]() mutable {
    StreamEvent aborted;
    aborted.terminal = true;
    aborted.reason = FinishReason::kAborted;
    producer.Push(std::move(aborted));
  });
  RequestStream stream = producer.MakeStream();
  StreamEvent failure;
  failure.terminal = true;
  failure.reason = FinishReason::kError;
  failure.num_prompt_tokens = engine_request.NumPromptTokens();
  failure.error =
      UnimplementedError("engine not available (integration pending)");
  producer.Push(std::move(failure));
  return stream;
}

void EngineCore::Cancel(RequestId id) {
  if (impl_ != nullptr) {
    impl_->Cancel(id);
    return;
  }
  INFERX_LOG(INFO) << "EngineCore::Cancel(" << id << ") — no engine yet";
}

void EngineCore::SetFailureHook(std::function<void(Status)> on_failure) {
  if (impl_ != nullptr) {
    impl_->SetFailureHook(std::move(on_failure));
    return;
  }
  failure_hook_ = std::move(on_failure);
}

void EngineCore::FireFailureHookForTest(Status status) {
  if (impl_ != nullptr) {
    impl_->FireFailureHook(std::move(status));
    return;
  }
  // "Invoked once" semantics: the real engine thread will fire and
  // clear the hook the same way.
  if (auto hook = std::exchange(failure_hook_, {})) {
    hook(std::move(status));
  }
}

void EngineCore::RequestStop() {
  if (impl_ != nullptr) impl_->RequestStop();
}

void EngineCore::WaitStopped() {
  if (impl_ != nullptr) impl_->WaitStopped();
}

}  // namespace inferx
