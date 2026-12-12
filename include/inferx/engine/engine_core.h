#ifndef INFERX_ENGINE_ENGINE_CORE_H_
#define INFERX_ENGINE_ENGINE_CORE_H_

#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#include "inferx/config/cache_config.h"
#include "inferx/config/execution_config.h"
#include "inferx/config/model_config.h"
#include "inferx/config/parallel_config.h"
#include "inferx/config/scheduler_config.h"
#include "inferx/core/status.h"
#include "inferx/engine/request.h"
#include "inferx/engine/request_stream.h"
#include "inferx/engine/request_types.h"

namespace inferx {

class EngineLoop;
class ModelRunner;
namespace test {
class EngineCorePeer;
}

/// Owns the engine thread and the model runner borrowed by its loop.
class EngineCore {
 public:
  static StatusOr<std::unique_ptr<EngineCore>> Create(
      const ModelConfig& model, const CacheConfig& cache,
      const SchedulerConfig& scheduler, const ExecutionConfig& execution,
      const ParallelConfig& parallel);

  ~EngineCore();
  EngineCore(const EngineCore&) = delete;
  EngineCore& operator=(const EngineCore&) = delete;

  StatusOr<RequestStream> Submit(Request request, TaskPoster poster);
  void Cancel(RequestId id);
  void SetFailureHook(std::function<void(Status)> hook);
  void RequestStop();
  void WaitStopped();

 private:
  friend class test::EngineCorePeer;
  explicit EngineCore(std::unique_ptr<EngineLoop> loop);
  void Start();

  // The executor and attention runtime borrow the runner until loop teardown.
  std::unique_ptr<ModelRunner> runner_;
  std::unique_ptr<EngineLoop> loop_;
  std::thread thread_;
  std::once_flag joined_;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_ENGINE_CORE_H_
