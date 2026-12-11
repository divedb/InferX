#ifndef INFERX_SERVER_ENGINE_CORE_H_
#define INFERX_SERVER_ENGINE_CORE_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/model_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/engine/request_types.h"
#include "server/inference_service.h"

namespace inferx::server {

/// \brief The in-process InferenceService over the real engine: a
///        background engine thread running the scheduler loop plus the
///        submit/cancel surface the HTTP layer talks to.
///
/// This is the process boundary candidate: the
/// InferenceService/RequestStream API is complete enough that the
/// engine could live behind an IPC/RPC implementation without touching
/// the HTTP layer. EngineCore is the single translation point between
/// the serving layer's GenerateRequest and the engine's internal
/// (mutable, scheduler-owned) Request — no engine type escapes this
/// class.
///
/// CURRENT STATE: API shape only. Submit fails every request through the
/// stream's normal terminal path (kError/UnimplementedError) so the HTTP
/// completion/embedding handlers exercise their full flow; the real
/// engine-thread loop lands with the engine integration
/// (docs/server_design.md §13, Step 5).
class EngineCore : public InferenceService {
 public:
  /// \brief Builds the engine (model load, KV cache pool, warm-up) and
  ///        starts its thread. Not yet implemented.
  static StatusOr<std::unique_ptr<EngineCore>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler, const ExecutionConfig& execution,
      const ParallelConfig& parallel);

  /// \brief Test seam: an EngineCore with no engine behind it — ids are
  ///        real, every submission terminates with kError immediately.
  static std::unique_ptr<EngineCore> CreateForTest();

  ~EngineCore();

  EngineCore(const EngineCore&) = delete;
  EngineCore& operator=(const EngineCore&) = delete;

  // ---- InferenceService -------------------------------------------------

  /// \brief Mints request ids (thread-safe; monotonic from 1).
  RequestId AllocateId() override;

  /// \brief Submits a request: translates GenerateRequest into the
  ///        engine-side Request and hands it to the engine thread.
  StatusOr<RequestStream> Submit(GenerateRequest request,
                                 TaskPoster poster) override;

  /// \brief Cancels a request (idempotent; unknown ids ignored).
  void Cancel(RequestId id) override;

  // ---- Lifecycle (owned by the composition root; ServerStack after
  //      Step 4 — handlers never see these) --------------------------------

  /// \brief Engine failure hook: invoked once, from the engine thread,
  ///        when a fatal engine error forces shutdown. RunServe wires it
  ///        to HttpServer::RequestShutdown().
  void SetFailureHook(std::function<void(Status)> on_failure);

  /// \brief Test seam: fires the failure hook exactly as the engine
  ///        thread will once it exists (once, on a fatal error).
  ///        Test-only.
  void FireFailureHookForTest(Status status);

  void RequestStop();
  void WaitStopped();

 private:
  EngineCore() = default;

  std::atomic<std::uint64_t> next_id_{1};
  std::function<void(Status)> failure_hook_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_ENGINE_CORE_H_
