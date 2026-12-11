#ifndef INFERX_TESTS_SERVER_FAKE_ENGINE_H_
#define INFERX_TESTS_SERVER_FAKE_ENGINE_H_

#include <atomic>
#include <utility>
#include <vector>

#include "server/inference_service.h"
#include "server/request_stream.h"
#include "server/serving_types.h"

namespace inferx::server {

/// \brief Deterministic InferenceService for handler-level tests:
///        Submit emits one token batch (the canned tokens) then a
///        kStopped terminal, synchronously — the consumer's Next() is
///        always ready and never suspends. Mirrors EngineCore's stub
///        abort semantics.
class FakeInferenceService : public InferenceService {
 public:
  /// \param tokens The output tokens every submission emits.
  explicit FakeInferenceService(std::vector<TokenId> tokens)
      : tokens_(std::move(tokens)) {}

  RequestId AllocateId() override {
    return next_id_.fetch_add(1, std::memory_order_relaxed);
  }

  StatusOr<RequestStream> Submit(GenerateRequest request,
                                 TaskPoster poster) override {
    RequestStreamProducer producer{std::move(poster)};
    producer.SetAbortHook([producer]() mutable {
      StreamEvent aborted;
      aborted.terminal = true;
      aborted.reason = FinishReason::kAborted;
      producer.Push(std::move(aborted));
    });

    RequestStream stream = producer.MakeStream();

    StreamEvent batch;
    batch.tokens = tokens_;
    producer.Push(std::move(batch));

    StreamEvent terminal;
    terminal.terminal = true;
    terminal.reason = FinishReason::kStopped;
    terminal.num_prompt_tokens =
        static_cast<int>(request.prompt_tokens.size());
    producer.Push(std::move(terminal));
    return stream;
  }

  void Cancel(RequestId) override {}

 private:
  std::vector<TokenId> tokens_;
  std::atomic<RequestId> next_id_{1};
};

}  // namespace inferx::server

#endif  // INFERX_TESTS_SERVER_FAKE_ENGINE_H_
