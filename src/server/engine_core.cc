#include "server/engine_core.h"

#include <utility>

#include "inferx/core/logging.h"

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

StatusOr<RequestStream> EngineCore::Submit(Request request,
                                           TaskPoster poster) {
  auto state = std::make_shared<RequestStream::State>();
  state->poster = std::move(poster);
  // No engine thread yet: fail through the stream's normal terminal path
  // so handlers run their complete flow. The real implementation submits
  // `request` to the scheduler loop and leaves the stream to the engine's
  // event deliveries.
  state->abort_hook = [state] {
    StreamEvent aborted;
    aborted.terminal = true;
    aborted.reason = FinishReason::kAborted;
    state->poster.post([state, aborted = std::move(aborted)]() mutable {
      // Re-dispatch through Push for the queue/waiter bookkeeping.
      RequestStream stream{state};
      stream.Push(std::move(aborted));
    });
  };
  RequestStream stream{state};
  StreamEvent failure;
  failure.terminal = true;
  failure.reason = FinishReason::kError;
  failure.num_prompt_tokens = request.NumPromptTokens();
  failure.error =
      UnimplementedError("engine not available (integration pending)");
  stream.Push(std::move(failure));
  return stream;
}

void EngineCore::Abort(RequestId id) {
  // TODO(engine): forward to the scheduler's AbortRequests (unknown ids
  // are ignored there); the engine then finishes the request with
  // kAborted and the stream terminates through Push.
  INFERX_LOG(INFO) << "EngineCore::Abort(" << id << ") — no engine yet";
}

void EngineCore::SetFailureHook(std::function<void(Status)> on_failure) {
  // TODO(engine): invoke once from the engine thread on fatal errors.
  failure_hook_ = std::move(on_failure);
}

void EngineCore::RequestStop() {
  // TODO(engine): signal the engine thread to exit its loop.
}

void EngineCore::WaitStopped() {
  // TODO(engine): join the engine thread.
}

}  // namespace inferx::server
