#include "inferx/engine/output_processor.h"

#include <utility>

#include "inferx/core/logging.h"

namespace inferx {

void OutputProcessor::Register(RequestId id, RequestStreamProducer producer) {
  producers_.insert_or_assign(id, std::move(producer));
}

void OutputProcessor::PumpTokens(const ModelRunnerOutput& result) {
  for (const SampledTokens& sample : result.samples) {
    if (sample.token_ids.empty()) continue;
    auto it = producers_.find(sample.request_id);
    if (it == producers_.end()) continue;
    StreamEvent event;
    event.tokens = sample.token_ids;
    it->second.Push(std::move(event));
  }
}

std::int64_t OutputProcessor::PendingTokens(RequestId id) const {
  auto it = producers_.find(id);
  return it == producers_.end() ? -1 : it->second.pending();
}

void OutputProcessor::ArmDrain(RequestId id, std::int64_t threshold,
                               std::function<void()> hook) {
  auto it = producers_.find(id);
  if (it == producers_.end()) return;
  it->second.ArmDrain(threshold, std::move(hook));
}

void OutputProcessor::Finish(const Request& request, Status error) {
  auto it = producers_.find(request.GetRequestId());
  if (it == producers_.end()) return;
  StreamEvent event;
  event.terminal = true;
  event.reason = request.GetFinishReason();
  event.num_prompt_tokens = request.NumPromptTokens();
  if (event.reason == FinishReason::kError && error.ok()) {
    error = InternalError("request failed in the engine");
  }
  event.error = std::move(error);
  it->second.Push(std::move(event));
  producers_.erase(it);
}

void OutputProcessor::FailRequest(RequestId id, Status error) {
  auto it = producers_.find(id);
  if (it == producers_.end()) return;
  DeliverError(it->second, std::move(error));
  producers_.erase(it);
}

void OutputProcessor::FailAll(Status error) {
  for (auto& [id, producer] : producers_) {
    DeliverError(producer, error);
  }
  producers_.clear();
}

void OutputProcessor::DeliverError(RequestStreamProducer producer,
                                   Status error) {
  StreamEvent event;
  event.terminal = true;
  event.reason = FinishReason::kError;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

}  // namespace inferx
