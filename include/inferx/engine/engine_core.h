#ifndef INFERX_ENGINE_ENGINE_CORE_H_
#define INFERX_ENGINE_ENGINE_CORE_H_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/model_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/engine/inference_service.h"
#include "inferx/engine/request_types.h"

namespace inferx {

/// \brief The in-process InferenceService over the real engine: a
///        background engine thread running the EngineLoop (command
///        queue → scheduler → model runner → output processor) plus
///        the submit/cancel surface the HTTP layer talks to
///        (docs/design_review.md §5.2).
///
/// This is the process boundary candidate: the
/// InferenceService/RequestStream API is complete enough that the
/// engine could live behind an IPC/RPC implementation without touching
/// the HTTP layer. EngineCore is the single translation point between
/// a client's GenerateRequest and the engine's internal (mutable,
/// scheduler-owned) Request — the translation itself happens on the
/// engine thread, inside EngineLoop::SubmitToScheduler; no engine type
/// escapes this class.
///
/// Create builds the model runner (model load, KV pool, warm-up) and
/// starts the engine thread; RequestStop/WaitStopped stop and join it
/// (the destructor does too, so a forgotten stop cannot leak the
/// thread). A fatal engine error fires the failure hook once from the
/// engine thread and fails every live stream, so HTTP consumers see
/// clean errors instead of hanging.
class EngineCore : public InferenceService {
 public:
  /// \brief Builds the engine (model load, KV cache pool, warm-up) and
  ///        starts its thread. Fails when the model cannot be loaded or
  ///        declares no EOS tokens.
  static StatusOr<std::unique_ptr<EngineCore>> Create(const ModelConfig& model,
                                                      const CacheConfig& cache,
                                                      const SchedulerConfig& scheduler,
                                                      const ExecutionConfig& execution,
                                                      const ParallelConfig& parallel);

  /// \brief Test seam: an EngineCore with no engine behind it — ids are
  ///        real, every submission terminates with kError immediately
  ///        through the stream's normal path.
  static std::unique_ptr<EngineCore> CreateForTest();

  ~EngineCore();

  EngineCore(const EngineCore&) = delete;
  EngineCore& operator=(const EngineCore&) = delete;

  // ---- InferenceService -------------------------------------------------

  /// \brief Mints request ids (thread-safe; monotonic from 1).
  RequestId AllocateId() override;

  /// \brief Submits a request: translates GenerateRequest into the
  ///        engine-side Request and hands it to the engine thread.
  StatusOr<RequestStream> Submit(GenerateRequest request, TaskPoster poster) override;

  /// \brief Cancels a request (idempotent; unknown ids ignored).
  void Cancel(RequestId id) override;

  // ---- Lifecycle (owned by the serving app's assembly root;
  //      handlers never see these) ----------------------------------------

  /// \brief Engine failure hook: invoked once, from the engine thread,
  ///        when a fatal engine error forces shutdown. ServeApp wires
  ///        it to HttpServer::Shutdown().
  void SetFailureHook(std::function<void(Status)> on_failure);

  /// \brief Test seam: fires the failure hook exactly as the engine
  ///        thread will once it exists (once, on a fatal error).
  ///        Test-only.
  void FireFailureHookForTest(Status status);

  void RequestStop();
  void WaitStopped();

 private:
  EngineCore() = default;

  /// The real engine (null for the CreateForTest stub).
  class Impl;
  std::unique_ptr<Impl> impl_;

  /// Id minting is shared by both paths (thread-safe; monotonic).
  std::atomic<std::uint64_t> next_id_{1};
  /// Stub-only: the failure hook storage (the real engine's hook lives
  /// in its EngineLoop).
  std::function<void(Status)> failure_hook_;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_ENGINE_CORE_H_
