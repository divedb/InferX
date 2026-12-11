#include "server/engine_core.h"

#include <utility>

#include "inferx/core/logging.h"
#include "inferx/engine/request.h"

namespace inferx::server {

// ---------------------------------------------------------------------------
// EngineCore

StatusOr<std::unique_ptr<EngineCore>> EngineCore::Create(
    const ModelConfig& /*model*/, const CacheConfig& /*cache*/,
    const SchedulerConfig& /*scheduler*/,
    const ExecutionConfig& /*execution*/,
    const ParallelConfig& /*parallel*/) {
  // TODO(engine): start the engine thread (model load, KV pool, warm-up)
  // and run the scheduler loop from src/dist/worker_main.cc as the body.
  return UnimplementedError("EngineCore: engine integration pending");
}

std::unique_ptr<EngineCore> EngineCore::CreateForTest() {
  return std::unique_ptr<EngineCore>(new EngineCore());
}

EngineCore::~EngineCore() = default;

RequestId EngineCore::AllocateId() {
  return next_id_.fetch_add(1, std::memory_order_relaxed);
}

StatusOr<RequestStream> EngineCore::Submit(GenerateRequest request,
                                           TaskPoster poster) {
  // Serving spec → engine request: the one place the boundary is
  // crossed. The engine's mutable Request (scheduler state machine)
  // stays inside this translation.
  Request engine_request(request.id, std::move(request.prompt_tokens),
                         std::move(request.sampling), request.arrival_time);

  RequestStreamProducer producer{std::move(poster)};
  // No engine thread yet: fail through the stream's normal terminal path
  // so handlers run their complete flow. The real implementation submits
  // `engine_request` to the scheduler loop, installs the abort→
  // AbortRequests forwarding, and leaves the stream to the engine's
  // event deliveries.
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
  // TODO(engine): forward to the scheduler's AbortRequests (unknown ids
  // are ignored there); the engine then finishes the request with
  // kAborted and the stream terminates through Push.
  INFERX_LOG(INFO) << "EngineCore::Cancel(" << id << ") — no engine yet";
}

void EngineCore::SetFailureHook(std::function<void(Status)> on_failure) {
  // TODO(engine): invoke once from the engine thread on fatal errors.
  failure_hook_ = std::move(on_failure);
}

void EngineCore::FireFailureHookForTest(Status status) {
  // "Invoked once" semantics: the real engine thread will fire and
  // clear the hook the same way.
  if (auto hook = std::exchange(failure_hook_, {})) {
    hook(std::move(status));
  }
}

void EngineCore::RequestStop() {
  // TODO(engine): signal the engine thread to exit its loop.
}

void EngineCore::WaitStopped() {
  // TODO(engine): join the engine thread.
}

}  // namespace inferx::server
