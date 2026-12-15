#include "inferx/engine/request.h"

#include <chrono>
#include <utility>

namespace inferx {

Request Request::Generate(Input prompt, sampling::SamplingParams params,
                          Generation::Stream stream) {
  return {.prompt = std::move(prompt),
          .task = Generation{.sampling = std::move(params), .stream = stream}};
}

Request Request::Embed(Input prompt) {
  return {.prompt = std::move(prompt), .task = Embedding{}};
}

RequestState::RequestState(RequestId id, std::vector<TokenId> prompt,
                           sampling::SamplingParams params, double arrival_time)
    : id_(id),
      all_token_ids_(std::move(prompt)),
      num_prompt_tokens_(static_cast<int>(all_token_ids_.size())),
      sampling_params_(std::move(params)),
      arrival_time_(arrival_time) {
  if (arrival_time_ == 0.0) {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    arrival_time_ = std::chrono::duration<double>(now).count();
  }
}

Status RequestState::AppendOutput(absl::Span<const TokenId> token_ids) {
  if (status_ != RequestStatus::kRunning) {
    return FailedPreconditionError("Request ", id_,
                                   " is not running; cannot append output tokens");
  }

  all_token_ids_.insert(all_token_ids_.end(), token_ids.begin(), token_ids.end());

  return OkStatus();
}

Status RequestState::MarkRunning() {
  if (status_ != RequestStatus::kWaiting) {
    return FailedPreconditionError("Request ", id_, " is not waiting");
  }

  status_ = RequestStatus::kRunning;

  return OkStatus();
}

Status RequestState::MarkWaiting() {
  if (status_ != RequestStatus::kPreempted) {
    return FailedPreconditionError("Request ", id_, " is not preempted");
  }

  status_ = RequestStatus::kWaiting;

  return OkStatus();
}

Status RequestState::Preempt() {
  if (status_ != RequestStatus::kRunning) {
    return FailedPreconditionError("Request ", id_, " is not running");
  }

  status_ = RequestStatus::kPreempted;
  num_computed_tokens_ = 0;
  ++num_preemptions_;

  return OkStatus();
}

Status RequestState::Finish(FinishReason reason, StopReason stop_reason) {
  if (IsFinished()) {
    return FailedPreconditionError("Request ", id_, " is already finished");
  }

  status_ = RequestStatus::kFinished;
  finish_reason_ = reason;
  stop_reason_ = std::move(stop_reason);

  return OkStatus();
}

}  // namespace inferx
