#ifndef INFERX_ENGINE_RANK_EXECUTOR_H_
#define INFERX_ENGINE_RANK_EXECUTOR_H_

#include <functional>
#include <thread>

#include "absl/synchronization/mutex.h"
#include "inferx/core/status.h"
#include "inferx/engine/scheduler_output.h"

namespace inferx {

/// \brief One persistent execution thread for a tensor-parallel rank
///        (docs/design_review.md §5.5).
///
/// Replaces the std::async-per-step dispatch of ExecuteGroup, which
/// created (and joined) one thread per rank per engine step — hundreds
/// of thread lifetimes per second under decode. This worker parks on
/// the mutex's Await between steps.
///
/// Contract: exactly one Submit in flight at a time — the group executes
/// a barrier between steps, so Submit/Wait alternate strictly from the
/// engine thread. The worker catches exceptions from the step function
/// and reports them as InternalError results.
class RankExecutor {
 public:
  using StepFn =
      std::function<StatusOr<ModelRunnerOutput>(const SchedulerOutput&)>;

  /// \param step The rank's step execution (a Worker's ExecuteModel).
  ///             Borrowed; must outlive the executor.
  explicit RankExecutor(StepFn step);

  /// \brief Stops (after any in-flight step) and joins the thread.
  ~RankExecutor();

  RankExecutor(const RankExecutor&) = delete;
  RankExecutor& operator=(const RankExecutor&) = delete;

  /// \brief Hands one step to the thread. Engine thread only; must not
  ///        be called while a previous step is still in flight.
  void Submit(const SchedulerOutput& step);

  /// \brief Blocks until the submitted step finished and returns its
  ///        result. Engine thread only.
  StatusOr<ModelRunnerOutput> Wait();

 private:
  /// The thread body: park → run one step → park, until Stop().
  void Loop();

  StepFn step_;
  std::thread thread_;

  absl::Mutex mu_;
  const SchedulerOutput* pending_ ABSL_GUARDED_BY(mu_) = nullptr;
  StatusOr<ModelRunnerOutput> result_ ABSL_GUARDED_BY(mu_);
  bool result_ready_ ABSL_GUARDED_BY(mu_) = false;
  bool stop_ ABSL_GUARDED_BY(mu_) = false;
};

}  // namespace inferx

#endif  // INFERX_ENGINE_RANK_EXECUTOR_H_
