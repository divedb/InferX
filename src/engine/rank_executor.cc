#include "engine/rank_executor.h"

#include <utility>

#include "inferx/core/logging.h"

namespace inferx {

RankExecutor::RankExecutor(StepFn step) : step_(std::move(step)) {
  thread_ = std::thread([this] { Loop(); });
}

RankExecutor::~RankExecutor() {
  {
    absl::MutexLock lock(&mu_);
    stop_ = true;
  }
  if (thread_.joinable()) thread_.join();
}

void RankExecutor::Submit(const SchedulerOutput& step) {
  absl::MutexLock lock(&mu_);
  // The group barrier guarantees Submit/Wait alternate; a violation
  // would overwrite an in-flight step's descriptor.
  if (pending_ != nullptr || result_ready_) {
    INFERX_LOG(ERROR) << "RankExecutor: submit while a step is in flight";
  }
  result_ready_ = false;
  pending_ = &step;
}

StatusOr<ModelRunnerOutput> RankExecutor::Wait() {
  absl::MutexLock lock(&mu_);
  const auto ready = [this] { return result_ready_; };
  mu_.Await(absl::Condition(&ready));
  result_ready_ = false;
  return std::move(result_);
}

void RankExecutor::Loop() {
  for (;;) {
    const SchedulerOutput* step = nullptr;
    {
      absl::MutexLock lock(&mu_);
      const auto work = [this] { return pending_ != nullptr || stop_; };
      mu_.Await(absl::Condition(&work));
      if (pending_ == nullptr) return;  // stop_ with no work left.
      step = pending_;
    }

    StatusOr<ModelRunnerOutput> result;
    try {
      result = step_(*step);
    } catch (const std::exception& error) {
      result = InternalError("rank execution threw: ", error.what());
    }

    {
      absl::MutexLock lock(&mu_);
      pending_ = nullptr;
      result_ = std::move(result);
      result_ready_ = true;
    }
  }
}

}  // namespace inferx
